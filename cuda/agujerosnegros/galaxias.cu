// galaxias_particles_blackholes.cu
// CUDA + OpenCV + FFmpeg particle renderer.
// This version intentionally does NOT draw a fake Gargantua illustration.
// The image is made from real particles:
//   - background stars
//   - thin accretion-disk particles
//   - gravitational lensing applied to particles behind each black hole
//   - black event-horizon mask only
// Revision v3: safe fly-by trajectory; camera never crosses the event horizon plane too closely
//   - HDR framebuffer + tone mapping to avoid white saturation

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

volatile std::sig_atomic_t g_shouldStop = 0;

void handleShutdownSignal(int signalNumber) {
    g_shouldStop = signalNumber;
}

void installShutdownHandlers() {
    std::signal(SIGINT, handleShutdownSignal);
    std::signal(SIGTERM, handleShutdownSignal);
#ifdef SIGHUP
    std::signal(SIGHUP, handleShutdownSignal);
#endif
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

#define WIDTH 1920
#define HEIGHT 1080
#define FPS 60

#define NUM_BLACK_HOLES 1
#define NUM_DISK_PARTICLES 1000000
#define NUM_STARS 420000

#define FOCAL_LENGTH 900.0f
#define CAMERA_SPEED 34.0f
#define BLACK_HOLE_SPACING 3200.0f
#define DELETE_DISTANCE_BEHIND 900.0f
#define BLACK_HOLE_INITIAL_DEPTH 1900.0f

#define STARFIELD_NEAR_Z 80.0f
#define STARFIELD_FAR_Z 4300.0f
#define STARFIELD_WIDTH 10800.0f
#define STARFIELD_HEIGHT 10500.0f

#define OUTPUT_FOLDER "videos_agujeros_negros"
#define VIDEO_SEGMENT_HOURS 1
#define VIDEO_SEGMENT_MINUTES 0
#define VIDEO_SEGMENT_SECONDS 0
#define VIDEO_SEGMENT_FRAMES ((VIDEO_SEGMENT_HOURS * 3600 + VIDEO_SEGMENT_MINUTES * 60 + VIDEO_SEGMENT_SECONDS) * FPS)

#define ENABLE_PREVIEW 1
#define PREVIEW_EVERY_N_FRAMES 300
#define STATS_EVERY_N_FRAMES 300

// H.265 output.
#define NVENC_PRESET "p6"
#define NVENC_TUNE "hq"
#define NVENC_CQ 23
#define NVENC_AQ_STRENGTH 8
#define H265_CRF 24
#define H265_PRESET "slow"
#define H265_PIX_FMT "yuv420p"

// Black-hole physics/visual controls in world units.
#define EVENT_RADIUS 82.0f
#define SHADOW_RADIUS 116.0f
#define INFLUENCE_RADIUS 620.0f
#define LENS_STRENGTH 1.45f

// Disk geometry. The disk is a real thin particle disk, not a 2D overlay.
#define DISK_INNER_RADIUS 118.0f
#define DISK_OUTER_RADIUS 560.0f
#define DISK_THICKNESS 1.15f
#define DISK_TILT_X 0.010f
#define DISK_TILT_Z 0.00f
#define DISK_EXPOSURE 0.22f
#define STAR_EXPOSURE 0.95f
#define DOPPLER_STRENGTH 1.10f

// Camera safety: the camera path is z-axis, so keep centers laterally away.
#define CAMERA_BLACK_HOLE_SAFE_RADIUS 430.0f
#define CAMERA_BLACK_HOLE_SAFE_RADIUS_JITTER 120.0f

// HDR postprocess. Keep bloom low; particles should create the look.
#define BLOOM_STRENGTH 0.055f
#define BLOOM_RADIUS 6
#define MOTION_BLUR_STRENGTH 0.10f
#define TONEMAP_EXPOSURE 0.78f
#define GAMMA_INV 0.45454545f

// Smooth camera roll.
#define CAMERA_ROLL_MAX_1 0.012f
#define CAMERA_ROLL_MAX_2 0.018f

struct Mat3 {
    float m[9];
};

struct DiskParticle {
    float x;
    float y;
    float z;
    float radius;
    float angle;
    float brightness;
    float visualRadius;
    float colorB;
    float colorG;
    float colorR;
};

struct Star {
    float x;
    float y;
    float z;
    float brightness;
    float radius;
    float colorB;
    float colorG;
    float colorR;
};

struct BlackHole {
    DiskParticle *d_diskParticles = nullptr;
    float centerX = 0.0f;
    float centerY = 0.0f;
    float centerZ = 0.0f;
    float rotationSpeed = 0.20f;
    float rotationPhase = 0.0f;
    float rotXSpeed = 0.0f;
    float rotYSpeed = 0.0f;
    float rotZSpeed = 0.0f;
    float rotXPhase = 0.0f;
    float rotYPhase = 0.0f;
    float rotZPhase = 0.0f;
    Mat3 diskOrientation;
};

struct BlackHoleGpu {
    float x;
    float y;
    float z;
    float eventRadius;
    float shadowRadius;
    float influenceRadius;
    float strength;
};

__host__ __device__ float fract01(float x) {
    return x - floorf(x);
}

__device__ float hashFloat(int n) {
    n = (n << 13) ^ n;
    return 1.0f - ((n * (n * n * 15731 + 789221) + 1376312589) & 0x7fffffff) / 1073741824.0f;
}

__device__ float random01(int seed) {
    return 0.5f + 0.5f * hashFloat(seed);
}

__device__ float smoothstep01(float edge0, float edge1, float x) {
    float t = fminf(1.0f, fmaxf(0.0f, (x - edge0) / (edge1 - edge0)));
    return t * t * (3.0f - 2.0f * t);
}

__device__ float3 applyCameraRoll(float3 v, float roll) {
    float c = cosf(roll);
    float s = sinf(roll);
    return make_float3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}

__device__ float3 mulMat3(const Mat3 &r, float3 v) {
    return make_float3(
        r.m[0] * v.x + r.m[1] * v.y + r.m[2] * v.z,
        r.m[3] * v.x + r.m[4] * v.y + r.m[5] * v.z,
        r.m[6] * v.x + r.m[7] * v.y + r.m[8] * v.z
    );
}

__device__ void addHdrPixel(float3 *fb, int x, int y, float b, float g, float r) {
    if (x < 0 || x >= WIDTH || y < 0 || y >= HEIGHT) return;
    int idx = y * WIDTH + x;
    atomicAdd(&fb[idx].x, b);
    atomicAdd(&fb[idx].y, g);
    atomicAdd(&fb[idx].z, r);
}

__device__ void drawSoftParticle(
    float3 *fb,
    int sx,
    int sy,
    float radius,
    float intensity,
    float colorB,
    float colorG,
    float colorR
) {
    int r = (int)ceilf(radius);
    float sigma = fmaxf(0.65f, radius * 0.48f);
    float twoSigma2 = 2.0f * sigma * sigma;

    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            float d2 = (float)(dx * dx + dy * dy);
            if (d2 > radius * radius) continue;
            float falloff = expf(-d2 / twoSigma2);
            float k = intensity * falloff;
            addHdrPixel(fb, sx + dx, sy + dy, colorB * k, colorG * k, colorR * k);
        }
    }
}

__device__ bool applyBlackHoleLensing(
    float3 cameraRelativePos,
    const BlackHoleGpu *blackHoles,
    int blackHoleCount,
    float cameraX,
    float cameraY,
    float cameraZ,
    float cameraRoll,
    float &sx,
    float &sy,
    float &brightnessMultiplier
) {
    brightnessMultiplier = 1.0f;

    if (cameraRelativePos.z <= 8.0f) {
        return false;
    }

    sx = WIDTH * 0.5f + FOCAL_LENGTH * cameraRelativePos.x / cameraRelativePos.z;
    sy = HEIGHT * 0.5f - FOCAL_LENGTH * cameraRelativePos.y / cameraRelativePos.z;

    for (int h = 0; h < blackHoleCount; h++) {
        BlackHoleGpu bh = blackHoles[h];

        float3 bhCamera = make_float3(
            bh.x - cameraX,
            bh.y - cameraY,
            bh.z - cameraZ
        );
        bhCamera = applyCameraRoll(bhCamera, cameraRoll);

        if (bhCamera.z <= 8.0f) continue;

        // Critical rule: only light that comes from behind the black hole can be bent by it.
        // Foreground disk particles stay normal, avoiding the fake "painted torus" look.
        if (cameraRelativePos.z <= bhCamera.z) continue;

        float depthRatio = bhCamera.z / cameraRelativePos.z;
        float rayXAtBlackHole = cameraRelativePos.x * depthRatio;
        float rayYAtBlackHole = cameraRelativePos.y * depthRatio;

        float dxWorld = rayXAtBlackHole - bhCamera.x;
        float dyWorld = rayYAtBlackHole - bhCamera.y;
        float worldDistance = sqrtf(dxWorld * dxWorld + dyWorld * dyWorld);

        if (worldDistance >= bh.influenceRadius) continue;
        if (worldDistance < bh.eventRadius) return false;

        float bhSx = WIDTH * 0.5f + FOCAL_LENGTH * bhCamera.x / bhCamera.z;
        float bhSy = HEIGHT * 0.5f - FOCAL_LENGTH * bhCamera.y / bhCamera.z;

        float dxScreen = sx - bhSx;
        float dyScreen = sy - bhSy;
        float screenDistance = sqrtf(dxScreen * dxScreen + dyScreen * dyScreen) + 0.0001f;

        float theta = atan2f(dyScreen, dxScreen);

        // Schwarzschild-inspired approximation. The important change compared with the
        // previous version is that we bend angularly around the shadow instead of pushing
        // pixels radially outward. This removes the vertical side-curtains.
        float impact = fmaxf(worldDistance, bh.eventRadius + 0.001f);
        float normalized = fminf(1.0f, impact / bh.influenceRadius);
        float influence = 1.0f - normalized;
        influence = influence * influence * (3.0f - 2.0f * influence);

        float nearCritical = expf(-powf((impact - bh.eventRadius * 1.72f) / (bh.eventRadius * 0.34f), 2.0f));
        float bendAngle = bh.strength * influence * powf(bh.eventRadius / impact, 1.45f);
        bendAngle += 0.42f * nearCritical;
        bendAngle = fminf(bendAngle, 0.92f);

        // Sign chosen from the side of the ray. It sends the back half of the disk
        // around the top/bottom of the shadow and creates a Gargantua-like lensed arc.
        float sideSign = (dyWorld >= 0.0f) ? 1.0f : -1.0f;
        theta += sideSign * bendAngle;

        // Near the photon orbit the apparent radius is compressed into a thin ring.
        float projectedShadow = FOCAL_LENGTH * bh.shadowRadius / bhCamera.z;
        projectedShadow = fmaxf(5.0f, projectedShadow);

        float ringRadius = projectedShadow * 1.08f;
        float criticalPull = 0.22f * nearCritical;
        screenDistance = screenDistance * (1.0f - criticalPull) + ringRadius * criticalPull;

        sx = bhSx + cosf(theta) * screenDistance;
        sy = bhSy + sinf(theta) * screenDistance;

        // Brighten rays close to the critical curve: this makes the photon ring
        // emerge from lensed particles, not from a painted overlay.
        brightnessMultiplier *= 1.0f + 1.10f * nearCritical;

        // Mild star/background magnification in the wider Einstein-ring area.
        float wideRing = expf(-powf((impact - bh.shadowRadius * 2.2f) / (bh.shadowRadius * 1.15f), 2.0f));
        brightnessMultiplier *= 1.0f + 0.42f * wideRing;
    }

    return true;
}

__global__ void clearHdr(float3 *fb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = WIDTH * HEIGHT;
    if (idx >= total) return;

    // Dark bluish space background in HDR BGR.
    fb[idx] = make_float3(0.0025f, 0.0018f, 0.0038f);
}

__global__ void recycleStars(Star *stars, int count, float cameraZ, int frameSeed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    if (stars[i].z < cameraZ + STARFIELD_NEAR_Z) {
        float rx = random01(i * 17 + frameSeed * 3);
        float ry = random01(i * 31 + frameSeed * 7);
        float rz = random01(i * 43 + frameSeed * 11);
        float rb = random01(i * 59 + frameSeed * 13);
        float rr = random01(i * 71 + frameSeed * 17);
        float rt = random01(i * 83 + frameSeed * 19);

        stars[i].x = (rx - 0.5f) * STARFIELD_WIDTH;
        stars[i].y = (ry - 0.5f) * STARFIELD_HEIGHT;
        stars[i].z = cameraZ + STARFIELD_FAR_Z + rz * 1800.0f;
        stars[i].brightness = 0.10f + rb * 0.95f;
        stars[i].radius = 0.65f + powf(rr, 8.5f) * 3.40f;

        if (rt < 0.12f) {
            stars[i].colorB = 0.45f; stars[i].colorG = 0.64f; stars[i].colorR = 1.18f;
        } else if (rt < 0.36f) {
            stars[i].colorB = 0.75f; stars[i].colorG = 0.90f; stars[i].colorR = 1.12f;
        } else if (rt < 0.78f) {
            stars[i].colorB = 1.06f; stars[i].colorG = 1.02f; stars[i].colorR = 0.92f;
        } else {
            stars[i].colorB = 1.30f; stars[i].colorG = 1.03f; stars[i].colorR = 0.64f;
        }
    }
}

__global__ void renderStars(
    const Star *stars,
    float3 *fb,
    int count,
    const BlackHoleGpu *blackHoles,
    int blackHoleCount,
    float cameraX,
    float cameraY,
    float cameraZ,
    float cameraRoll
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    Star s = stars[i];

    float3 pos = make_float3(s.x - cameraX, s.y - cameraY, s.z - cameraZ);
    pos = applyCameraRoll(pos, cameraRoll);
    if (pos.z <= 8.0f) return;

    float sxFloat = 0.0f;
    float syFloat = 0.0f;
    float lensBrightness = 1.0f;

    if (!applyBlackHoleLensing(pos, blackHoles, blackHoleCount, cameraX, cameraY, cameraZ, cameraRoll, sxFloat, syFloat, lensBrightness)) {
        return;
    }

    int sx = (int)sxFloat;
    int sy = (int)syFloat;
    if (sx < -6 || sx >= WIDTH + 6 || sy < -6 || sy >= HEIGHT + 6) return;

    float depthFade = fminf(1.0f, 1200.0f / pos.z);
    float intensity = s.brightness * depthFade * lensBrightness * STAR_EXPOSURE;

    float projectedRadius = s.radius;
    if (pos.z < 360.0f) projectedRadius += 0.60f;
    if (pos.z < 160.0f) projectedRadius += 1.00f;

    drawSoftParticle(fb, sx, sy, projectedRadius, intensity, s.colorB, s.colorG, s.colorR);
}

__global__ void renderDiskParticles(
    const DiskParticle *particles,
    float3 *fb,
    int count,
    Mat3 diskOrientation,
    float centerX,
    float centerY,
    float centerZ,
    float rotationAngle,
    const BlackHoleGpu *blackHoles,
    int blackHoleCount,
    float cameraX,
    float cameraY,
    float cameraZ,
    float cameraRoll
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    DiskParticle p = particles[i];

    float c = cosf(rotationAngle);
    float s = sinf(rotationAngle);

    // Real rotation of disk particles around the black hole.
    float3 local = make_float3(
        c * p.x - s * p.z,
        p.y,
        s * p.x + c * p.z
    );

    float3 world = mulMat3(diskOrientation, local);
    world.x += centerX;
    world.y += centerY;
    world.z += centerZ;

    float3 pos = make_float3(world.x - cameraX, world.y - cameraY, world.z - cameraZ);
    pos = applyCameraRoll(pos, cameraRoll);
    if (pos.z <= 8.0f) return;

    float sxFloat = 0.0f;
    float syFloat = 0.0f;
    float lensBrightness = 1.0f;

    if (!applyBlackHoleLensing(pos, blackHoles, blackHoleCount, cameraX, cameraY, cameraZ, cameraRoll, sxFloat, syFloat, lensBrightness)) {
        return;
    }

    int sx = (int)sxFloat;
    int sy = (int)syFloat;
    if (sx < -10 || sx >= WIDTH + 10 || sy < -10 || sy >= HEIGHT + 10) return;

    // Visibility fade by depth and center distance.
    float depthFade = fminf(1.0f, 1250.0f / pos.z);

    // Doppler-ish asymmetry based on tangential velocity projected to screen X.
    // This creates one bright side and one dim side, but it is still particle-based.
    float tangentX = -sinf(p.angle + rotationAngle);
    float doppler = 1.0f + DOPPLER_STRENGTH * tangentX;
    doppler = fmaxf(0.18f, doppler);
    doppler = doppler * doppler;

    // Inner disk hotter/brighter, outer disk cooler/dimmer.
    float radialHot = 1.0f - fminf(1.0f, (p.radius - DISK_INNER_RADIUS) / (DISK_OUTER_RADIUS - DISK_INNER_RADIUS));
    float innerBoost = 0.55f + 1.45f * radialHot * radialHot;

    float intensity = p.brightness * depthFade * lensBrightness * doppler * innerBoost * DISK_EXPOSURE;

    float projectedRadius = p.visualRadius;
    if (pos.z < 320.0f) projectedRadius += 0.50f;
    if (pos.z < 170.0f) projectedRadius += 0.90f;

    drawSoftParticle(fb, sx, sy, projectedRadius, intensity, p.colorB, p.colorG, p.colorR);
}

__global__ void renderEventHorizonMasks(
    float3 *fb,
    const BlackHoleGpu *blackHoles,
    int blackHoleCount,
    float cameraX,
    float cameraY,
    float cameraZ,
    float cameraRoll
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blackHoleCount) return;

    BlackHoleGpu bh = blackHoles[i];
    float3 pos = make_float3(bh.x - cameraX, bh.y - cameraY, bh.z - cameraZ);
    pos = applyCameraRoll(pos, cameraRoll);
    if (pos.z <= 8.0f) return;

    int sx = (int)(WIDTH * 0.5f + FOCAL_LENGTH * pos.x / pos.z);
    int sy = (int)(HEIGHT * 0.5f - FOCAL_LENGTH * pos.y / pos.z);
    float rPixels = FOCAL_LENGTH * bh.shadowRadius / pos.z;
    rPixels = fmaxf(5.0f, fminf(190.0f, rPixels));

    int r = (int)ceilf(rPixels);
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            int x = sx + dx;
            int y = sy + dy;
            if (x < 0 || x >= WIDTH || y < 0 || y >= HEIGHT) continue;

            float d = sqrtf((float)(dx * dx + dy * dy));
            if (d > rPixels) continue;

            float edge = smoothstep01(rPixels * 0.78f, rPixels, d);
            int idx = y * WIDTH + x;

            // Pure black event/shadow mask with a soft edge. No colored ring is drawn here.
            fb[idx].x *= edge * 0.08f;
            fb[idx].y *= edge * 0.08f;
            fb[idx].z *= edge * 0.08f;
        }
    }
}

__device__ float clampTo01(float v) {
    return fminf(1.0f, fmaxf(0.0f, v));
}

__global__ void postProcessGpu(
    const float3 *src,
    float3 *accum,
    uchar3 *dst,
    long long frameIndex
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = WIDTH * HEIGHT;
    if (idx >= total) return;

    int x = idx % WIDTH;
    int y = idx / WIDTH;

    float3 base = src[idx];

    float3 glow = make_float3(0.0f, 0.0f, 0.0f);
    int samples = 0;

    for (int dy = -BLOOM_RADIUS; dy <= BLOOM_RADIUS; dy += 2) {
        int yy = y + dy;
        if (yy < 0 || yy >= HEIGHT) continue;

        for (int dx = -BLOOM_RADIUS; dx <= BLOOM_RADIUS; dx += 2) {
            int xx = x + dx;
            if (xx < 0 || xx >= WIDTH) continue;
            float3 c = src[yy * WIDTH + xx];
            glow.x += c.x;
            glow.y += c.y;
            glow.z += c.z;
            samples++;
        }
    }

    if (samples > 0) {
        glow.x /= (float)samples;
        glow.y /= (float)samples;
        glow.z /= (float)samples;
    }

    float3 color = make_float3(
        base.x + glow.x * BLOOM_STRENGTH,
        base.y + glow.y * BLOOM_STRENGTH,
        base.z + glow.z * BLOOM_STRENGTH
    );

    float3 oldAccum = accum[idx];
    if (frameIndex == 0) {
        oldAccum = color;
    } else {
        oldAccum.x = color.x * (1.0f - MOTION_BLUR_STRENGTH) + oldAccum.x * MOTION_BLUR_STRENGTH;
        oldAccum.y = color.y * (1.0f - MOTION_BLUR_STRENGTH) + oldAccum.y * MOTION_BLUR_STRENGTH;
        oldAccum.z = color.z * (1.0f - MOTION_BLUR_STRENGTH) + oldAccum.z * MOTION_BLUR_STRENGTH;
    }
    accum[idx] = oldAccum;

    color.x = color.x * 0.72f + oldAccum.x * 0.28f;
    color.y = color.y * 0.72f + oldAccum.y * 0.28f;
    color.z = color.z * 0.72f + oldAccum.z * 0.28f;

    // Simple photographic tone mapping in HDR, then gamma correction.
    color.x = 1.0f - expf(-color.x * TONEMAP_EXPOSURE);
    color.y = 1.0f - expf(-color.y * TONEMAP_EXPOSURE);
    color.z = 1.0f - expf(-color.z * TONEMAP_EXPOSURE);

    color.x = powf(clampTo01(color.x), GAMMA_INV);
    color.y = powf(clampTo01(color.y), GAMMA_INV);
    color.z = powf(clampTo01(color.z), GAMMA_INV);

    dst[idx] = make_uchar3(
        (unsigned char)(color.x * 255.0f),
        (unsigned char)(color.y * 255.0f),
        (unsigned char)(color.z * 255.0f)
    );
}

Mat3 rotationX(float a) {
    float c = cosf(a), s = sinf(a);
    return Mat3{{1,0,0, 0,c,-s, 0,s,c}};
}

Mat3 rotationY(float a) {
    float c = cosf(a), s = sinf(a);
    return Mat3{{c,0,s, 0,1,0, -s,0,c}};
}

Mat3 rotationZ(float a) {
    float c = cosf(a), s = sinf(a);
    return Mat3{{c,-s,0, s,c,0, 0,0,1}};
}

Mat3 multiply(const Mat3 &a, const Mat3 &b) {
    Mat3 r{};
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            r.m[row * 3 + col] =
                a.m[row * 3 + 0] * b.m[0 * 3 + col] +
                a.m[row * 3 + 1] * b.m[1 * 3 + col] +
                a.m[row * 3 + 2] * b.m[2 * 3 + col];
        }
    }
    return r;
}

float fractHost(float x) {
    return x - std::floor(x);
}

float valueNoise2D(float x, float y) {
    float v = std::sin(x * 12.9898f + y * 78.233f) * 43758.5453f;
    return fractHost(v);
}

float smoothNoise2D(float x, float y) {
    float ix = std::floor(x);
    float iy = std::floor(y);
    float fx = x - ix;
    float fy = y - iy;

    float a = valueNoise2D(ix, iy);
    float b = valueNoise2D(ix + 1, iy);
    float c = valueNoise2D(ix, iy + 1);
    float d = valueNoise2D(ix + 1, iy + 1);

    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);

    float ab = a + (b - a) * ux;
    float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

float fbmNoise2D(float x, float y) {
    float total = 0.0f;
    float amplitude = 0.55f;
    float frequency = 1.0f;
    float norm = 0.0f;

    for (int octave = 0; octave < 5; octave++) {
        total += smoothNoise2D(x * frequency, y * frequency) * amplitude;
        norm += amplitude;
        frequency *= 2.03f;
        amplitude *= 0.52f;
    }

    return total / std::max(0.0001f, norm);
}

void keepBlackHoleAwayFromCameraPath(float &x, float &y) {
    float d = std::sqrt(x * x + y * y);
    if (d >= CAMERA_BLACK_HOLE_SAFE_RADIUS) return;

    float nx = 0.70710678f;
    float ny = 0.70710678f;
    if (d > 0.0001f) {
        nx = x / d;
        ny = y / d;
    }

    x = nx * CAMERA_BLACK_HOLE_SAFE_RADIUS;
    y = ny * CAMERA_BLACK_HOLE_SAFE_RADIUS;
}

void diskColor(float radius, float selector, float &b, float &g, float &r) {
    float hot = 1.0f - std::min(1.0f, (radius - DISK_INNER_RADIUS) / (DISK_OUTER_RADIUS - DISK_INNER_RADIUS));
    hot = std::max(0.0f, hot);

    // BGR multipliers: outer orange/red, inner white/gold.
    float outerB = 0.055f;
    float outerG = 0.32f;
    float outerR = 1.45f;

    float midB = 0.23f;
    float midG = 0.92f;
    float midR = 2.10f;

    float innerB = 1.15f;
    float innerG = 1.78f;
    float innerR = 2.35f;

    if (hot < 0.55f) {
        float t = hot / 0.55f;
        b = outerB + (midB - outerB) * t;
        g = outerG + (midG - outerG) * t;
        r = outerR + (midR - outerR) * t;
    } else {
        float t = (hot - 0.55f) / 0.45f;
        b = midB + (innerB - midB) * t;
        g = midG + (innerG - midG) * t;
        r = midR + (innerR - midR) * t;
    }

    // Some blue-white hot spots and darker dust lanes, still particle-based.
    if (selector < 0.025f && radius < DISK_OUTER_RADIUS * 0.72f) {
        b *= 1.65f;
        g *= 1.25f;
        r *= 0.78f;
    } else if (selector > 0.94f) {
        b *= 0.52f;
        g *= 0.62f;
        r *= 0.80f;
    }
}

std::vector<DiskParticle> createDiskParticles(std::mt19937 &gen) {
    std::vector<DiskParticle> particles;
    particles.reserve(NUM_DISK_PARTICLES);

    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    float noiseSeedA = unit(gen) * 2000.0f + 17.0f;
    float noiseSeedB = unit(gen) * 2000.0f + 31.0f;

    for (int i = 0; i < NUM_DISK_PARTICLES; i++) {
        float u = unit(gen);
        float radius = DISK_INNER_RADIUS + powf(u, 1.55f) * (DISK_OUTER_RADIUS - DISK_INNER_RADIUS);
        float angle = unit(gen) * 2.0f * (float)M_PI;

        // Coherent clumpy noise. It makes the disk granular, not a flat graphic band.
        float n1 = fbmNoise2D(noiseSeedA + cosf(angle) * radius * 0.026f, noiseSeedB + sinf(angle) * radius * 0.026f);
        float n2 = fbmNoise2D(noiseSeedA + radius * 0.018f, noiseSeedB + angle * 2.7f);

        radius += (n1 - 0.5f) * 2.0f;
        radius = std::max(DISK_INNER_RADIUS, std::min(DISK_OUTER_RADIUS, radius));

        DiskParticle p;
        p.radius = radius;
        p.angle = angle;

        p.x = cosf(angle) * radius;
        p.z = sinf(angle) * radius;
        p.y = normal(gen) * DISK_THICKNESS;

        float hot = 1.0f - std::min(1.0f, (radius - DISK_INNER_RADIUS) / (DISK_OUTER_RADIUS - DISK_INNER_RADIUS));
        float radialBrightness = 0.22f + 1.70f * hot * hot;
        float clump = 0.36f + 1.20f * n1 + 0.60f * n2;

        // Dark lanes and bright filaments.
        if (n2 < 0.24f) clump *= 0.55f;
        if (n1 > 0.84f) clump *= 1.25f;

        p.brightness = radialBrightness * clump;
        p.visualRadius = 0.34f + powf(unit(gen), 8.5f) * 1.10f;

        diskColor(radius, unit(gen), p.colorB, p.colorG, p.colorR);

        particles.push_back(p);
    }

    return particles;
}

std::vector<Star> createStars(std::mt19937 &gen, float cameraZ) {
    std::vector<Star> stars;
    stars.reserve(NUM_STARS);

    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::uniform_real_distribution<float> posX(-STARFIELD_WIDTH * 0.5f, STARFIELD_WIDTH * 0.5f);
    std::uniform_real_distribution<float> posY(-STARFIELD_HEIGHT * 0.5f, STARFIELD_HEIGHT * 0.5f);
    std::uniform_real_distribution<float> posZ(cameraZ + STARFIELD_NEAR_Z, cameraZ + STARFIELD_FAR_Z);

    for (int i = 0; i < NUM_STARS; i++) {
        Star s;
        s.x = posX(gen);
        s.y = posY(gen);
        s.z = posZ(gen);
        s.brightness = 0.10f + unit(gen) * 0.95f;
        s.radius = 0.65f + powf(unit(gen), 8.5f) * 3.40f;

        float ct = unit(gen);
        if (ct < 0.12f) {
            s.colorB = 0.45f; s.colorG = 0.64f; s.colorR = 1.18f;
        } else if (ct < 0.36f) {
            s.colorB = 0.75f; s.colorG = 0.90f; s.colorR = 1.12f;
        } else if (ct < 0.78f) {
            s.colorB = 1.06f; s.colorG = 1.02f; s.colorR = 0.92f;
        } else {
            s.colorB = 1.30f; s.colorG = 1.03f; s.colorR = 0.64f;
        }

        stars.push_back(s);
    }

    return stars;
}

void destroyBlackHole(BlackHole &bh) {
    if (bh.d_diskParticles != nullptr) {
        cudaFree(bh.d_diskParticles);
        bh.d_diskParticles = nullptr;
    }
}

void createBlackHole(BlackHole &bh, float centerZ, std::mt19937 &gen) {
    destroyBlackHole(bh);

    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::uniform_real_distribution<float> posY(-110.0f, 110.0f);
    std::uniform_real_distribution<float> sideJitter(-CAMERA_BLACK_HOLE_SAFE_RADIUS_JITTER, CAMERA_BLACK_HOLE_SAFE_RADIUS_JITTER);
    std::uniform_real_distribution<float> speed(0.08f, 0.20f);
    std::uniform_real_distribution<float> phase(0.0f, 2.0f * (float)M_PI);
    std::uniform_real_distribution<float> tilt(-0.10f, 0.10f);

    std::vector<DiskParticle> particles = createDiskParticles(gen);

    cudaMalloc(&bh.d_diskParticles, sizeof(DiskParticle) * particles.size());
    cudaMemcpy(
        bh.d_diskParticles,
        particles.data(),
        sizeof(DiskParticle) * particles.size(),
        cudaMemcpyHostToDevice
    );

    // Streaming setup: the black-hole system is placed in world space ahead of
    // the camera and recycled later, exactly like the starfield. It is not pinned
    // to cameraZ, so it grows naturally as it approaches the camera.
    float sign = (unit(gen) < 0.5f) ? -1.0f : 1.0f;
    bh.centerX = sign * (CAMERA_BLACK_HOLE_SAFE_RADIUS + sideJitter(gen));
    bh.centerY = posY(gen);
    bh.centerZ = centerZ;

    keepBlackHoleAwayFromCameraPath(bh.centerX, bh.centerY);

    // The base disk is a thin Saturn-like ring. Small random base tilt plus
    // slow independent rotations around all three axes avoids a static postcard
    // orientation while keeping the disk physically particle-based.
    bh.diskOrientation = multiply(
        rotationZ(tilt(gen) * 0.30f),
        multiply(rotationY(tilt(gen) * 0.45f), rotationX(DISK_TILT_X + tilt(gen) * 0.70f))
    );

    bh.rotationSpeed = speed(gen);
    bh.rotationPhase = phase(gen);
    bh.rotXSpeed = 0.010f + 0.020f * unit(gen);
    bh.rotYSpeed = 0.008f + 0.018f * unit(gen);
    bh.rotZSpeed = 0.006f + 0.014f * unit(gen);
    bh.rotXPhase = phase(gen);
    bh.rotYPhase = phase(gen);
    bh.rotZPhase = phase(gen);

    std::cout << "New particle black hole at Z=" << bh.centerZ
              << " X=" << bh.centerX
              << " Y=" << bh.centerY
              << std::endl;
}

std::string currentDateTimeString() {
    auto now = std::chrono::system_clock::now();
    std::time_t nowTime = std::chrono::system_clock::to_time_t(now);
    std::tm localTime{};
#ifdef _WIN32
    localtime_s(&localTime, &nowTime);
#else
    localtime_r(&nowTime, &localTime);
#endif
    std::ostringstream oss;
    oss << std::put_time(&localTime, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string shellQuote(const std::string &text) {
    std::string quoted = "'";
    for (char c : text) {
        if (c == '\'') quoted += "'\\''";
        else quoted += c;
    }
    quoted += "'";
    return quoted;
}

std::string formatDuration(double seconds) {
    if (seconds < 0.0 || !std::isfinite(seconds)) seconds = 0.0;
    long long total = (long long)(seconds + 0.5);
    long long hours = total / 3600;
    long long minutes = (total % 3600) / 60;
    long long secs = total % 60;
    std::ostringstream oss;
    oss << std::setw(2) << std::setfill('0') << hours
        << ":" << std::setw(2) << std::setfill('0') << minutes
        << ":" << std::setw(2) << std::setfill('0') << secs;
    return oss.str();
}

unsigned long long safeFileSizeBytes(const std::string &path) {
    try {
        if (std::filesystem::exists(path)) return (unsigned long long)std::filesystem::file_size(path);
    } catch (...) {}
    return 0ULL;
}

double bytesToMiB(unsigned long long bytes) {
    return (double)bytes / (1024.0 * 1024.0);
}

std::string makeVideoFilename(int segmentIndex) {
    std::filesystem::create_directories(OUTPUT_FOLDER);
    std::ostringstream oss;
    oss << OUTPUT_FOLDER
        << "/agujeros_negros_particulas_"
        << currentDateTimeString()
        << "_segment_"
        << std::setw(5) << std::setfill('0') << segmentIndex
        << ".mp4";
    return oss.str();
}

class FfmpegH265Writer {
private:
    FILE *pipe = nullptr;
    std::string filename;
    long long writtenFrames = 0;
    bool usingNvenc = false;

    bool commandWorks(const std::string &cmd) {
        int result = std::system(cmd.c_str());
        return result == 0;
    }

    bool hevcNvencAvailable() {
        std::ostringstream test;
        test << "ffmpeg -hide_banner -loglevel error -y "
             << "-f lavfi -i testsrc2=size=128x72:rate=30 "
             << "-t 0.2 "
             << "-c:v hevc_nvenc "
             << "-preset " << NVENC_PRESET << " "
             << "-tune " << NVENC_TUNE << " "
             << "-rc vbr "
             << "-cq " << NVENC_CQ << " "
             << "-b:v 0 "
             << "-spatial-aq 1 "
             << "-temporal-aq 1 "
             << "-aq-strength " << NVENC_AQ_STRENGTH << " "
             << "-multipass fullres "
             << "-f null - > /dev/null 2>&1";
        return commandWorks(test.str());
    }

public:
    bool open(int segmentIndex) {
        close();
        filename = makeVideoFilename(segmentIndex);
        writtenFrames = 0;
        usingNvenc = hevcNvencAvailable();

        std::ostringstream cmd;
        cmd << "ffmpeg -y "
            << "-hide_banner -loglevel warning "
            << "-f rawvideo "
            << "-pix_fmt bgr24 "
            << "-s " << WIDTH << "x" << HEIGHT << " "
            << "-r " << FPS << " "
            << "-i - "
            << "-an ";

        if (usingNvenc) {
            cmd << "-c:v hevc_nvenc "
                << "-preset " << NVENC_PRESET << " "
                << "-tune " << NVENC_TUNE << " "
                << "-rc vbr "
                << "-cq " << NVENC_CQ << " "
                << "-b:v 0 "
                << "-spatial-aq 1 "
                << "-temporal-aq 1 "
                << "-aq-strength " << NVENC_AQ_STRENGTH << " "
                << "-multipass fullres ";
        } else {
            cmd << "-c:v libx265 "
                << "-preset " << H265_PRESET << " "
                << "-crf " << H265_CRF << " ";
        }

        cmd << "-pix_fmt " << H265_PIX_FMT << " "
            << "-movflags +faststart "
            << shellQuote(filename);

        pipe = popen(cmd.str().c_str(), "w");
        if (!pipe) {
            std::cerr << "ERROR: Could not start ffmpeg for file: " << filename << std::endl;
            return false;
        }

        std::cout << "Recording new H.265/HEVC video segment: " << filename << std::endl;
        if (usingNvenc) {
            std::cout << "Encoder: hevc_nvenc | preset=" << NVENC_PRESET
                      << " | tune=" << NVENC_TUNE
                      << " | CQ=" << NVENC_CQ
                      << " | AQ=" << NVENC_AQ_STRENGTH << std::endl;
        } else {
            std::cout << "Encoder: libx265 fallback | preset=" << H265_PRESET
                      << " | CRF=" << H265_CRF << std::endl;
        }

        return true;
    }

    bool write(const cv::Mat &frame) {
        if (!pipe) return false;
        if (frame.empty()) return false;
        if (frame.cols != WIDTH || frame.rows != HEIGHT || frame.type() != CV_8UC3) {
            std::cerr << "ERROR: Frame format does not match ffmpeg rawvideo input." << std::endl;
            return false;
        }

        cv::Mat contiguous;
        const cv::Mat *src = &frame;
        if (!frame.isContinuous()) {
            frame.copyTo(contiguous);
            src = &contiguous;
        }

        size_t bytes = size_t(WIDTH) * size_t(HEIGHT) * 3;
        size_t written = fwrite(src->data, 1, bytes, pipe);
        if (written != bytes) {
            std::cerr << "ERROR: Could not write complete frame to ffmpeg pipe." << std::endl;
            return false;
        }

        writtenFrames++;
        return true;
    }

    unsigned long long getCurrentFileSizeBytes() const {
        if (filename.empty()) return 0ULL;
        return safeFileSizeBytes(filename);
    }

    void close() {
        if (pipe) {
            int result = pclose(pipe);
            pipe = nullptr;
            std::cout << "Closed video segment: " << filename
                      << " | frames=" << writtenFrames << std::endl;
            if (result != 0) {
                std::cerr << "WARNING: ffmpeg finished with non-zero status: " << result << std::endl;
            }
        }
    }

    ~FfmpegH265Writer() {
        close();
    }
};

int main() {
    installShutdownHandlers();

    std::random_device rd;
    std::mt19937 gen(rd());

    std::uniform_real_distribution<float> rollPhaseDist(0.0f, 2.0f * (float)M_PI);
    std::uniform_real_distribution<float> rollFreqDist(0.045f, 0.105f);

    float cameraRollPhase1 = rollPhaseDist(gen);
    float cameraRollPhase2 = rollPhaseDist(gen);
    float cameraRollFreq1 = rollFreqDist(gen);
    float cameraRollFreq2 = rollFreqDist(gen) * 0.53f;

    float3 *d_hdr = nullptr;
    float3 *d_accumulated = nullptr;
    uchar3 *d_display = nullptr;
    Star *d_stars = nullptr;
    BlackHoleGpu *d_blackHoles = nullptr;

    cudaMalloc(&d_hdr, sizeof(float3) * WIDTH * HEIGHT);
    cudaMalloc(&d_accumulated, sizeof(float3) * WIDTH * HEIGHT);
    cudaMalloc(&d_display, sizeof(uchar3) * WIDTH * HEIGHT);
    cudaMalloc(&d_blackHoles, sizeof(BlackHoleGpu) * NUM_BLACK_HOLES);
    cudaMemset(d_accumulated, 0, sizeof(float3) * WIDTH * HEIGHT);

    float cameraX = 0.0f;
    float cameraY = 0.0f;
    float cameraZ = -1200.0f;
    float cameraRoll = 0.0f;

    std::vector<Star> stars = createStars(gen, cameraZ);
    cudaMalloc(&d_stars, sizeof(Star) * stars.size());
    cudaMemcpy(d_stars, stars.data(), sizeof(Star) * stars.size(), cudaMemcpyHostToDevice);

    std::vector<BlackHole> blackHoles(NUM_BLACK_HOLES);
    float farthestBlackHoleZ = 0.0f;

    for (int i = 0; i < NUM_BLACK_HOLES; i++) {
        float z = cameraZ + BLACK_HOLE_INITIAL_DEPTH + i * BLACK_HOLE_SPACING;
        createBlackHole(blackHoles[i], z, gen);
        farthestBlackHoleZ = z;
    }

    std::vector<BlackHoleGpu> blackHolesGpu(NUM_BLACK_HOLES);

    auto uploadBlackHoles = [&]() {
        for (int i = 0; i < NUM_BLACK_HOLES; i++) {
            blackHolesGpu[i].x = blackHoles[i].centerX;
            blackHolesGpu[i].y = blackHoles[i].centerY;
            blackHolesGpu[i].z = blackHoles[i].centerZ;
            blackHolesGpu[i].eventRadius = EVENT_RADIUS;
            blackHolesGpu[i].shadowRadius = SHADOW_RADIUS;
            blackHolesGpu[i].influenceRadius = INFLUENCE_RADIUS;
            blackHolesGpu[i].strength = LENS_STRENGTH;
        }

        cudaMemcpy(
            d_blackHoles,
            blackHolesGpu.data(),
            sizeof(BlackHoleGpu) * blackHolesGpu.size(),
            cudaMemcpyHostToDevice
        );
    };

    uploadBlackHoles();

    int blockSize = 256;
    int pixelBlocks = (WIDTH * HEIGHT + blockSize - 1) / blockSize;
    int starBlocks = (NUM_STARS + blockSize - 1) / blockSize;
    int diskBlocks = (NUM_DISK_PARTICLES + blockSize - 1) / blockSize;
    int blackHoleBlocks = (NUM_BLACK_HOLES + blockSize - 1) / blockSize;

    cv::Mat frame(HEIGHT, WIDTH, CV_8UC3);
    FfmpegH265Writer videoWriter;

    long long frameIndex = 0;
    long long segmentFrameIndex = 0;
    int videoSegmentIndex = 1;

    auto renderStartTime = std::chrono::steady_clock::now();
    auto segmentStartTime = renderStartTime;
    auto lastStatsTime = renderStartTime;
    long long lastStatsFrameIndex = 0;
    unsigned long long lastStatsFileSizeBytes = 0ULL;

    if (!videoWriter.open(videoSegmentIndex)) {
        return 1;
    }

    std::cout << "Particle-based streaming Saturn-like accretion disk with black-hole lensing." << std::endl;
    std::cout << "No fake 2D black-hole illustration is drawn." << std::endl;
    std::cout << "Only particles, gravitational lensing, and a black event-horizon mask are used. Black holes are world-space objects that approach the camera and rotate slowly on all three axes." << std::endl;
    std::cout << "Each video segment lasts " << formatDuration((double)VIDEO_SEGMENT_FRAMES / FPS) << "." << std::endl;
#if ENABLE_PREVIEW
    std::cout << "Preview enabled every " << PREVIEW_EVERY_N_FRAMES << " frames." << std::endl;
#endif

    while (!g_shouldStop) {
        float time = frameIndex / float(FPS);
        cameraZ = -1200.0f + time * CAMERA_SPEED;

        cameraRoll =
            CAMERA_ROLL_MAX_1 * sinf(time * cameraRollFreq1 + cameraRollPhase1) +
            CAMERA_ROLL_MAX_2 * sinf(time * cameraRollFreq2 + cameraRollPhase2);

        bool blackHolesChanged = false;

        // Black holes are now real world-space objects. The camera moves toward
        // them, they pass by, and then they are recycled far ahead.
        for (BlackHole &bh : blackHoles) {
            if (bh.centerZ < cameraZ - DELETE_DISTANCE_BEHIND) {
                farthestBlackHoleZ += BLACK_HOLE_SPACING;
                createBlackHole(bh, farthestBlackHoleZ, gen);
                blackHolesChanged = true;
            }
        }

        if (blackHolesChanged || frameIndex == 0) {
            uploadBlackHoles();
        }

        clearHdr<<<pixelBlocks, blockSize>>>(d_hdr);

        recycleStars<<<starBlocks, blockSize>>>(d_stars, NUM_STARS, cameraZ, (int)frameIndex);

        renderStars<<<starBlocks, blockSize>>>(
            d_stars,
            d_hdr,
            NUM_STARS,
            d_blackHoles,
            NUM_BLACK_HOLES,
            cameraX,
            cameraY,
            cameraZ,
            cameraRoll
        );

        for (BlackHole &bh : blackHoles) {
            float rotationAngle = bh.rotationPhase + time * bh.rotationSpeed;
            Mat3 liveOrientation = multiply(
                rotationZ(bh.rotZPhase + time * bh.rotZSpeed),
                multiply(
                    rotationY(bh.rotYPhase + time * bh.rotYSpeed),
                    multiply(rotationX(bh.rotXPhase + time * bh.rotXSpeed), bh.diskOrientation)
                )
            );

            renderDiskParticles<<<diskBlocks, blockSize>>>(
                bh.d_diskParticles,
                d_hdr,
                NUM_DISK_PARTICLES,
                liveOrientation,
                bh.centerX,
                bh.centerY,
                bh.centerZ,
                rotationAngle,
                d_blackHoles,
                NUM_BLACK_HOLES,
                cameraX,
                cameraY,
                cameraZ,
                cameraRoll
            );
        }

        // This is the only explicit black-hole drawing: a black shadow mask.
        // The disk/ring/arc appearance must come from particles and lensing.
        renderEventHorizonMasks<<<blackHoleBlocks, blockSize>>>(
            d_hdr,
            d_blackHoles,
            NUM_BLACK_HOLES,
            cameraX,
            cameraY,
            cameraZ,
            cameraRoll
        );

        postProcessGpu<<<pixelBlocks, blockSize>>>(
            d_hdr,
            d_accumulated,
            d_display,
            frameIndex
        );

        cudaMemcpy(frame.data, d_display, sizeof(uchar3) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost);

        if (!videoWriter.write(frame)) {
            std::cerr << "ERROR: Stopping because video frame could not be written." << std::endl;
            break;
        }

        segmentFrameIndex++;

#if ENABLE_PREVIEW
        if (frameIndex % PREVIEW_EVERY_N_FRAMES == 0) {
            cv::namedWindow("Particle black holes - virtual framebuffer", cv::WINDOW_NORMAL);
            cv::resizeWindow("Particle black holes - virtual framebuffer", 960, 540);
            cv::imshow("Particle black holes - virtual framebuffer", frame);
            if (cv::waitKey(30) == 27) {
                g_shouldStop = 27;
                break;
            }
        }
#endif

        if (segmentFrameIndex >= VIDEO_SEGMENT_FRAMES) {
            videoWriter.close();
            videoSegmentIndex++;
            segmentFrameIndex = 0;
            segmentStartTime = std::chrono::steady_clock::now();
            lastStatsTime = segmentStartTime;
            lastStatsFrameIndex = frameIndex;
            lastStatsFileSizeBytes = 0ULL;

            if (!videoWriter.open(videoSegmentIndex)) break;
        }

        if (frameIndex > 0 && frameIndex % STATS_EVERY_N_FRAMES == 0) {
            auto now = std::chrono::steady_clock::now();
            double totalElapsedSeconds = std::chrono::duration<double>(now - renderStartTime).count();
            double segmentElapsedSeconds = std::chrono::duration<double>(now - segmentStartTime).count();
            double recentElapsedSeconds = std::chrono::duration<double>(now - lastStatsTime).count();
            long long recentFrames = frameIndex - lastStatsFrameIndex;

            double averageFpsTotal = frameIndex > 0 ? (double)frameIndex / std::max(0.001, totalElapsedSeconds) : 0.0;
            double averageFpsSegment = segmentFrameIndex > 0 ? (double)segmentFrameIndex / std::max(0.001, segmentElapsedSeconds) : 0.0;
            double recentFps = recentFrames > 0 ? (double)recentFrames / std::max(0.001, recentElapsedSeconds) : 0.0;
            double progressPercent = 100.0 * (double)segmentFrameIndex / (double)VIDEO_SEGMENT_FRAMES;
            long long remainingSegmentFrames = std::max(0LL, (long long)VIDEO_SEGMENT_FRAMES - segmentFrameIndex);
            double etaSeconds = remainingSegmentFrames / std::max(0.001, averageFpsSegment);

            unsigned long long currentFileSizeBytes = videoWriter.getCurrentFileSizeBytes();
            unsigned long long recentBytes = currentFileSizeBytes >= lastStatsFileSizeBytes ? currentFileSizeBytes - lastStatsFileSizeBytes : 0ULL;
            double recentMiBPerSecond = bytesToMiB(recentBytes) / std::max(0.001, recentElapsedSeconds);

            std::cout << std::fixed << std::setprecision(2)
                      << "[frame " << frameIndex << "] "
                      << "segment=" << videoSegmentIndex
                      << " progress=" << progressPercent << "%"
                      << " recent_fps=" << recentFps
                      << " avg_fps_segment=" << averageFpsSegment
                      << " avg_fps_total=" << averageFpsTotal
                      << " ETA=" << formatDuration(etaSeconds)
                      << " file=" << bytesToMiB(currentFileSizeBytes) << " MiB"
                      << " write_rate=" << recentMiBPerSecond << " MiB/s"
                      << std::endl;

            lastStatsTime = now;
            lastStatsFrameIndex = frameIndex;
            lastStatsFileSizeBytes = currentFileSizeBytes;
        }

        frameIndex++;
    }

    videoWriter.close();

    for (BlackHole &bh : blackHoles) destroyBlackHole(bh);

    if (d_stars) cudaFree(d_stars);
    if (d_blackHoles) cudaFree(d_blackHoles);
    if (d_hdr) cudaFree(d_hdr);
    if (d_accumulated) cudaFree(d_accumulated);
    if (d_display) cudaFree(d_display);

    cv::destroyAllWindows();

    std::cout << "Finished cleanly." << std::endl;
    return 0;
}
