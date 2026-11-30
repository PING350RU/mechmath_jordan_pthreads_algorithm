#include "functions.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pthread.h>

using namespace std;

namespace {

struct Shared {
    int n;
    int threads;
    Matrix& a;
    Matrix& inverse;
    int col = -1;
    int inverseBegin = 0;
    int inverseEnd = 0;
    int finished = 0;
    pthread_mutex_t mutex{};
    pthread_cond_t start{};
    pthread_cond_t done{};
};

struct WorkerArgs {
    Shared* shared;
    int id;
    pthread_t thread;
};

void eliminateRows(const Shared& s, int id, int col, int begin, int end) {
    const double* pivotA = s.a[col].data();
    const double* pivotInverse = s.inverse[col].data();

    for (int64_t row = id; row < s.n; row += s.threads) {
        if (row == col) continue;

        double* rowA = s.a[row].data();
        double factor = rowA[col];
        rowA[col] = 0.0;
        if (factor == 0.0) continue;

        for (int j = col + 1; j < s.n; j++) {
            rowA[j] -= factor * pivotA[j];
        }

        double* rowInverse = s.inverse[row].data();
        for (int j = begin; j < end; j++) {
            rowInverse[j] -= factor * pivotInverse[j];
        }
    }
}

void* worker(void* pointer) {
    const auto& arg = *static_cast<WorkerArgs*>(pointer);
    Shared& s = *arg.shared;
    pthread_mutex_lock(&s.mutex);

    for (int col = 0; col < s.n; col++) {
        while (s.col < col) {
            pthread_cond_wait(&s.start, &s.mutex);
        }
        if (s.col == s.n) break;

        const int begin = s.inverseBegin;
        const int end = s.inverseEnd;
        pthread_mutex_unlock(&s.mutex);

        eliminateRows(s, arg.id, col, begin, end);

        pthread_mutex_lock(&s.mutex);
        if (++s.finished == s.threads) {
            pthread_cond_signal(&s.done);
        }
    }

    pthread_mutex_unlock(&s.mutex);
    return nullptr;
}

int invert(Shared& s, double scale) {
    Matrix& a = s.a;
    Matrix& inverse = s.inverse;
    const double eps = numeric_limits<double>::epsilon();

    for (int col = 0; col < s.n; col++) {
        int mainRow = col;
        for (int row = col + 1; row < s.n; row++) {
            if (abs(a[row][col]) > abs(a[mainRow][col])) {
                mainRow = row;
            }
        }

        double pivot = a[mainRow][col];
        if (!isfinite(pivot) || abs(pivot) / scale <= eps) return 1;

        swap(a[col], a[mainRow]);
        swap(inverse[col], inverse[mainRow]);

        for (int j = col + 1; j < s.n; j++) {
            a[col][j] /= pivot;
        }
        a[col][col] = 1.0;

        for (double& value : inverse[col]) {
            value /= pivot;
        }

        int begin = 0;
        int end = s.n;
        while (begin < end && inverse[col][begin] == 0.0) begin++;
        while (end > begin && inverse[col][end - 1] == 0.0) end--;

        if (s.threads == 1) {
            eliminateRows(s, 0, col, begin, end);
        } else {
            pthread_mutex_lock(&s.mutex);
            s.col = col;
            s.inverseBegin = begin;
            s.inverseEnd = end;
            s.finished = 0;
            pthread_cond_broadcast(&s.start);

            while (s.finished < s.threads) {
                pthread_cond_wait(&s.done, &s.mutex);
            }
            pthread_mutex_unlock(&s.mutex);
        }
    }

    for (const auto& row : inverse) {
        for (double value : row) {
            if (!isfinite(value)) return 1;
        }
    }
    return 0;
}

}

int jordanInverse(int n, Matrix& a, Matrix& inverse, int threads) {
    double scale = 0.0;
    for (int i = 0; i < n; i++) {
        fill(inverse[i].begin(), inverse[i].end(), 0.0);
        inverse[i][i] = 1.0;
        for (double value : a[i]) {
            scale = max(scale, abs(value));
        }
    }
    if (scale == 0.0) return 1;

    Shared s{n, threads, a, inverse};
    if (threads == 1) return invert(s, scale);

    vector<WorkerArgs> workers(threads);
    if (pthread_mutex_init(&s.mutex, nullptr)) return 2;
    if (pthread_cond_init(&s.start, nullptr)) {
        pthread_mutex_destroy(&s.mutex);
        return 2;
    }
    if (pthread_cond_init(&s.done, nullptr)) {
        pthread_cond_destroy(&s.start);
        pthread_mutex_destroy(&s.mutex);
        return 2;
    }

    int started = 0;
    for (; started < threads; started++) {
        WorkerArgs& arg = workers[started];
        arg.shared = &s;
        arg.id = started;
        if (pthread_create(&arg.thread, nullptr, worker, &arg)) break;
    }

    int status = started == threads ? invert(s, scale) : 2;

    pthread_mutex_lock(&s.mutex);
    s.col = s.n;
    pthread_cond_broadcast(&s.start);
    pthread_mutex_unlock(&s.mutex);

    for (int id = 0; id < started; id++) {
        pthread_join(workers[id].thread, nullptr);
    }

    pthread_cond_destroy(&s.done);
    pthread_cond_destroy(&s.start);
    pthread_mutex_destroy(&s.mutex);
    return status;
}
