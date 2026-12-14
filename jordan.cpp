#include "functions.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pthread.h>

using namespace std;

namespace {

constexpr int block = 8;

struct Shared {
    int n, threads;
    Matrix& a;
    Matrix& work;
    int first = -1;
    int last = 0;
    int begin[block]{}, end[block]{};
    int finished = 0;
    pthread_mutex_t mutex{};
    pthread_cond_t start{}, done{};
};

struct WorkerArgs {
    Shared* shared;
    int id;
    pthread_t thread;
};

void eliminate(const Shared& s, double* row, int col) {
    double factor = row[col];
    if (factor == 0.0) return;
    row[col] = 0.0;
    const double* pivot = s.a[col].data();
    const int k = col - s.first;
    for (int j = s.begin[k]; j < s.end[k]; ++j)
        row[j] -= factor * pivot[j];
}

bool prepare(Shared& s, double scale, vector<int>& order) {
    const int b = s.first;
    for (int i = b; i < s.n; ++i)
        for (int c = b; c < s.last; ++c)
            s.work[c][i] = s.a[i][c];

    for (int c = b; c < s.last; ++c) {
        double* column = s.work[c].data();
        for (int q = b; q < c; ++q) {
            double x = s.a[q][c];
            if (x == 0.0) continue;
            const double* factors = s.work[q].data();
            for (int i = c; i < s.n; ++i)
                column[i] -= factors[i] * x;
        }

        int best = c;
        for (int i = c + 1; i < s.n; ++i)
            if (abs(column[i]) > abs(column[best])) best = i;
        double pivot = column[best];
        if (!isfinite(pivot) || abs(pivot) / scale <= numeric_limits<double>::epsilon())
            return false;

        if (best != c) {
            swap(s.a[c], s.a[best]);
            swap(order[c], order[best]);
            for (int j = b; j < s.last; ++j)
                swap(s.work[j][c], s.work[j][best]);
        }

        double* row = s.a[c].data();
        for (int q = b; q < c; ++q) eliminate(s, row, q);
        row[c] = 1.0;
        int lo = 0, hi = s.n;
        while (lo < c && row[lo] == 0.0) ++lo;
        while (hi > c + 1 && row[hi - 1] == 0.0) --hi;
        for (int j = lo; j < hi; ++j) row[j] /= pivot;
        s.begin[c - b] = lo;
        s.end[c - b] = hi;
    }
    return true;
}

void subtract4(double* row, int l, int r, const double* const* p, const double* f) {
    for (int j = l; j < r; ++j) {
        double x = row[j];
        x -= f[0] * p[0][j];
        x -= f[1] * p[1][j];
        x -= f[2] * p[2][j];
        x -= f[3] * p[3][j];
        row[j] = x;
    }
}

void updateRows(const Shared& s, int id) {
    const int b = s.first, e = s.last;
    for (int64_t i = id; i < s.n; i += s.threads) {
        if (i >= b && i < e) continue;
        double* row = s.a[i].data();
        double factors[block];
        const double* pivots[block];
        int count = 0;
        for (int c = b; c < e; ++c) {
            double f = row[c];
            if (f == 0.0) continue;
            const double* p = s.a[c].data();
            factors[count] = f;
            pivots[count++] = p;
            row[c] = 0.0;
            for (int j = b; j < e; ++j) row[j] -= f * p[j];
        }
        int k = 0;
        for (; k + 4 <= count; k += 4) {
            subtract4(row, 0, b, pivots + k, factors + k);
            subtract4(row, e, s.n, pivots + k, factors + k);
        }
        for (; k < count; ++k) {
            for (int j = 0; j < b; ++j) row[j] -= factors[k] * pivots[k][j];
            for (int j = e; j < s.n; ++j) row[j] -= factors[k] * pivots[k][j];
        }
    }
}

void* worker(void* pointer) {
    auto& arg = *static_cast<WorkerArgs*>(pointer);
    Shared& s = *arg.shared;
    int previous = -1;
    pthread_mutex_lock(&s.mutex);
    for (;;) {
        while (s.first == previous) pthread_cond_wait(&s.start, &s.mutex);
        if (s.first == s.n) break;
        previous = s.first;
        pthread_mutex_unlock(&s.mutex);
        updateRows(s, arg.id);
        pthread_mutex_lock(&s.mutex);
        if (++s.finished == s.threads - 1) pthread_cond_signal(&s.done);
    }
    pthread_mutex_unlock(&s.mutex);
    return nullptr;
}

int invert(Shared& s, double scale, vector<int>& order) {
    for (int b = 0; b < s.n; b = s.last) {
        if (s.threads > 1) pthread_mutex_lock(&s.mutex);
        s.first = b;
        s.last = b + min(block, s.n - b);
        if (!prepare(s, scale, order)) {
            if (s.threads > 1) {
                s.first = s.n;
                pthread_mutex_unlock(&s.mutex);
            }
            return 1;
        }
        if (s.threads > 1) {
            s.finished = 0;
            pthread_cond_broadcast(&s.start);
            pthread_mutex_unlock(&s.mutex);
        }
        updateRows(s, 0);
        if (s.threads > 1) {
            pthread_mutex_lock(&s.mutex);
            while (s.finished < s.threads - 1) pthread_cond_wait(&s.done, &s.mutex);
            pthread_mutex_unlock(&s.mutex);
        }

        for (int i = b; i < s.last; ++i)
            for (int c = i + 1; c < s.last; ++c)
                eliminate(s, s.a[i].data(), c);
    }

    for (int i = 0; i < s.n; ++i) {
        for (int j = 0; j < s.n; ++j) {
            if (!isfinite(s.a[i][j])) return 1;
            s.work[i][order[j]] = s.a[i][j];
            s.a[i][j] = (i == j);
        }
    }
    return 0;
}

}

int jordanInverse(int n, Matrix& a, Matrix& inverse, int threads) {
    double scale = 0.0;
    for (const auto& row : a)
        for (double value : row) scale = max(scale, abs(value));
    if (scale == 0.0) return 1;
    vector<int> order(n);
    iota(order.begin(), order.end(), 0);
    threads = min(threads, n);
    Shared s{n, threads, a, inverse};
    if (threads == 1) return invert(s, scale, order);
    vector<WorkerArgs> workers(threads - 1);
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
    for (; started < threads - 1; started++) {
        WorkerArgs& arg = workers[started];
        arg.shared = &s;
        arg.id = started + 1;
        if (pthread_create(&arg.thread, nullptr, worker, &arg)) break;
    }

    int status = started == threads - 1 ? invert(s, scale, order) : 2;

    pthread_mutex_lock(&s.mutex);
    s.first = s.n;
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
