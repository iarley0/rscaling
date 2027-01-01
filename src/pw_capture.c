#include <pipewire/pipewire.h>
#include <spa/param/video/format-utils.h>
#include <spa/param/props.h>
#include <spa/debug/types.h>
#include <spa/param/video/type-info.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define RSCALING_PW_MAX_DIM 16384u

static pthread_once_t g_pw_init_once = PTHREAD_ONCE_INIT;

static void do_pw_init(void) {
    pw_init(NULL, NULL);
}

struct rscaling_pw_capture {
    struct pw_thread_loop *loop;
    struct pw_stream *stream;
    struct spa_video_info_raw format;
    int has_format;
    pthread_mutex_t mu;
    uint8_t *frame_buf;
    uint32_t frame_w;
    uint32_t frame_h;
    uint64_t frame_seq;
};

static void on_param_changed(void *userdata, uint32_t id, const struct spa_pod *param) {
    struct rscaling_pw_capture *cap = userdata;
    if (param == NULL || id != SPA_PARAM_Format) {
        return;
    }
    if (spa_format_video_raw_parse(param, &cap->format) < 0) {
        return;
    }
    cap->has_format = 1;
}

static void on_process(void *userdata) {
    struct rscaling_pw_capture *cap = userdata;
    struct pw_buffer *b = pw_stream_dequeue_buffer(cap->stream);
    if (b == NULL) {
        return;
    }

    struct spa_buffer *buf = b->buffer;
    if (!cap->has_format || buf == NULL || buf->n_datas == 0 ||
        buf->datas[0].data == NULL || buf->datas[0].chunk == NULL) {
        pw_stream_queue_buffer(cap->stream, b);
        return;
    }

    uint32_t w = cap->format.size.width;
    uint32_t h = cap->format.size.height;
    int32_t raw_stride = buf->datas[0].chunk->stride;
    uint32_t offset = buf->datas[0].chunk->offset;
    uint32_t chunk_size = buf->datas[0].chunk->size;
    int32_t chunk_flags = buf->datas[0].chunk->flags;
    uint32_t maxsize = buf->datas[0].maxsize;

    if (w == 0 || h == 0 || w > RSCALING_PW_MAX_DIM || h > RSCALING_PW_MAX_DIM ||
        raw_stride <= 0 || chunk_size == 0 || (chunk_flags & SPA_CHUNK_FLAG_CORRUPTED) != 0) {
        pw_stream_queue_buffer(cap->stream, b);
        return;
    }

    size_t row_bytes = (size_t)w * 4u;
    size_t stride = (size_t)raw_stride;
    if (stride < row_bytes || stride > (size_t)maxsize) {
        pw_stream_queue_buffer(cap->stream, b);
        return;
    }

    uint64_t required_span = (uint64_t)(h - 1u) * (uint64_t)stride + (uint64_t)row_bytes;
    if ((uint64_t)offset > (uint64_t)maxsize ||
        required_span > (uint64_t)maxsize - (uint64_t)offset ||
        required_span > (uint64_t)chunk_size) {
        pw_stream_queue_buffer(cap->stream, b);
        return;
    }

    const uint8_t *src = (const uint8_t *)buf->datas[0].data + offset;
    size_t need = (size_t)w * (size_t)h * 4u;

    pthread_mutex_lock(&cap->mu);
    if (cap->frame_w != w || cap->frame_h != h || cap->frame_buf == NULL) {
        uint8_t *nb = realloc(cap->frame_buf, need);
        if (nb != NULL) {
            cap->frame_buf = nb;
            cap->frame_w = w;
            cap->frame_h = h;
        }
    }

    /* Only copy if allocation matches current frame dimensions (prevents overflow on realloc failure) */
    if (cap->frame_buf != NULL && cap->frame_w == w && cap->frame_h == h) {
        uint32_t fmt = cap->format.format;
        for (uint32_t y = 0; y < h; y++) {
            const uint8_t *row_in = src + (size_t)y * stride;
            uint8_t *row_out = cap->frame_buf + (size_t)y * row_bytes;
            if (fmt == SPA_VIDEO_FORMAT_BGRx || fmt == SPA_VIDEO_FORMAT_BGRA) {
                for (uint32_t x = 0; x < w; x++) {
                    row_out[x * 4u + 0u] = row_in[x * 4u + 2u];
                    row_out[x * 4u + 1u] = row_in[x * 4u + 1u];
                    row_out[x * 4u + 2u] = row_in[x * 4u + 0u];
                    row_out[x * 4u + 3u] = (fmt == SPA_VIDEO_FORMAT_BGRA) ? row_in[x * 4u + 3u] : 255u;
                }
            } else if (fmt == SPA_VIDEO_FORMAT_RGBx) {
                for (uint32_t x = 0; x < w; x++) {
                    row_out[x * 4u + 0u] = row_in[x * 4u + 0u];
                    row_out[x * 4u + 1u] = row_in[x * 4u + 1u];
                    row_out[x * 4u + 2u] = row_in[x * 4u + 2u];
                    row_out[x * 4u + 3u] = 255u;
                }
            } else {
                memcpy(row_out, row_in, row_bytes);
            }
        }
        cap->frame_seq++;
    }
    pthread_mutex_unlock(&cap->mu);

    pw_stream_queue_buffer(cap->stream, b);
}

static const struct pw_stream_events stream_events = {
    PW_VERSION_STREAM_EVENTS,
    .param_changed = on_param_changed,
    .process = on_process,
};

int rscaling_pw_available(void) {
    pthread_once(&g_pw_init_once, do_pw_init);
    return 1;
}

const char *rscaling_pw_header_version(void) {
    return pw_get_headers_version();
}

struct rscaling_pw_capture *rscaling_pw_start(uint32_t node_id) {
    pthread_once(&g_pw_init_once, do_pw_init);

    struct rscaling_pw_capture *cap = calloc(1, sizeof(*cap));
    if (cap == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(&cap->mu, NULL) != 0) {
        free(cap);
        return NULL;
    }

    cap->loop = pw_thread_loop_new("rscaling-pw", NULL);
    if (cap->loop == NULL) {
        pthread_mutex_destroy(&cap->mu);
        free(cap);
        return NULL;
    }

    struct pw_properties *props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Video",
        PW_KEY_MEDIA_CATEGORY, "Capture",
        PW_KEY_MEDIA_ROLE, "Screen",
        NULL
    );

    pw_thread_loop_lock(cap->loop);
    cap->stream = pw_stream_new_simple(
        pw_thread_loop_get_loop(cap->loop),
        "rscaling-capture",
        props,
        &stream_events,
        cap
    );
    if (cap->stream == NULL) {
        pw_thread_loop_unlock(cap->loop);
        pw_thread_loop_destroy(cap->loop);
        pthread_mutex_destroy(&cap->mu);
        free(cap);
        return NULL;
    }

    uint8_t buffer[1024];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
    struct spa_rectangle def_size = SPA_RECTANGLE(1280, 720);
    struct spa_rectangle min_size = SPA_RECTANGLE(1, 1);
    struct spa_rectangle max_size = SPA_RECTANGLE(7680, 4320);
    struct spa_fraction def_fps = SPA_FRACTION(60, 1);
    struct spa_fraction min_fps = SPA_FRACTION(0, 1);
    struct spa_fraction max_fps = SPA_FRACTION(240, 1);

    /* Index 0 is the default value; indices 1..4 are the accepted enum alternatives */
    const struct spa_pod *params[1];
    params[0] = spa_pod_builder_add_object(
        &b,
        SPA_TYPE_OBJECT_Format, SPA_PARAM_EnumFormat,
        SPA_FORMAT_mediaType, SPA_POD_Id(SPA_MEDIA_TYPE_video),
        SPA_FORMAT_mediaSubtype, SPA_POD_Id(SPA_MEDIA_SUBTYPE_raw),
        SPA_FORMAT_VIDEO_format, SPA_POD_CHOICE_ENUM_Id(
            5,
            SPA_VIDEO_FORMAT_BGRx,
            SPA_VIDEO_FORMAT_BGRx,
            SPA_VIDEO_FORMAT_BGRA,
            SPA_VIDEO_FORMAT_RGBx,
            SPA_VIDEO_FORMAT_RGBA
        ),
        SPA_FORMAT_VIDEO_size, SPA_POD_CHOICE_RANGE_Rectangle(&def_size, &min_size, &max_size),
        SPA_FORMAT_VIDEO_framerate, SPA_POD_CHOICE_RANGE_Fraction(&def_fps, &min_fps, &max_fps)
    );

    enum pw_stream_flags flags = (enum pw_stream_flags)(
        PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS
    );
    int rc = pw_stream_connect(cap->stream, PW_DIRECTION_INPUT, node_id, flags, params, 1);
    if (rc < 0) {
        pw_stream_destroy(cap->stream);
        pw_thread_loop_unlock(cap->loop);
        pw_thread_loop_destroy(cap->loop);
        pthread_mutex_destroy(&cap->mu);
        free(cap);
        return NULL;
    }

    pw_thread_loop_unlock(cap->loop);
    if (pw_thread_loop_start(cap->loop) < 0) {
        pw_thread_loop_lock(cap->loop);
        pw_stream_destroy(cap->stream);
        pw_thread_loop_unlock(cap->loop);
        pw_thread_loop_destroy(cap->loop);
        pthread_mutex_destroy(&cap->mu);
        free(cap);
        return NULL;
    }

    return cap;
}

int rscaling_pw_take_frame(
    struct rscaling_pw_capture *cap,
    uint8_t **out_ptr,
    uint32_t *out_w,
    uint32_t *out_h,
    uint64_t *last_seq
) {
    if (cap == NULL || out_ptr == NULL || out_w == NULL || out_h == NULL || last_seq == NULL) {
        return 0;
    }
    pthread_mutex_lock(&cap->mu);
    if (cap->frame_buf == NULL || cap->frame_w == 0 || cap->frame_h == 0 ||
        cap->frame_seq == *last_seq) {
        pthread_mutex_unlock(&cap->mu);
        return 0;
    }
    size_t len = (size_t)cap->frame_w * (size_t)cap->frame_h * 4u;
    uint8_t *copy = malloc(len);
    if (copy == NULL) {
        pthread_mutex_unlock(&cap->mu);
        return 0;
    }
    memcpy(copy, cap->frame_buf, len);
    *out_ptr = copy;
    *out_w = cap->frame_w;
    *out_h = cap->frame_h;
    *last_seq = cap->frame_seq;
    pthread_mutex_unlock(&cap->mu);
    return 1;
}

void rscaling_pw_free_frame(uint8_t *ptr) {
    free(ptr);
}

void rscaling_pw_stop(struct rscaling_pw_capture *cap) {
    if (cap == NULL) {
        return;
    }
    pw_thread_loop_stop(cap->loop);
    pw_stream_destroy(cap->stream);
    pw_thread_loop_destroy(cap->loop);
    pthread_mutex_destroy(&cap->mu);
    free(cap->frame_buf);
    free(cap);
}
