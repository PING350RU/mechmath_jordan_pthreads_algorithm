#include "functions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <new>
#include <iostream>
#include <pthread.h>
#include <string>

using namespace std;

bool readInt(const char* text, int& value) {
    try {
        size_t pos = 0;
        value = stoi(text, &pos);
        return text[pos] == '\0';
    } catch (...) {
        return false;
    }
}

void printMatrix(const Matrix& a, int rows, int cols, int m) {
    for (int i = 0; i < min(rows, m); i++) {
        for (int j = 0; j < min(cols, m); j++) {
            printf(" %10.3e", a[i][j]);
        }
        printf("\n");
    }
}

namespace {

constexpr int batch = 4;

struct ResidualTask {
    const Matrix* a;
    const Matrix* inverse;
    const vector<int>* begin;
    const vector<int>* end;
    int id, threads;
    vector<double> tmp;
    double sum = 0.0;
};

void* residualWorker(void* pointer) {
    auto& t = *static_cast<ResidualTask*>(pointer);
    const Matrix& a = *t.a;
    const Matrix& inverse = *t.inverse;
    const int n = static_cast<int>(a.size());
    auto& tmp = t.tmp;
    double sum = 0.0;
    for (int64_t i = t.id; i < n; i += int64_t(batch) * t.threads) {
        const int rows = min<int64_t>(batch, 1 + (n - 1 - i) / t.threads);
        fill(tmp.begin(), tmp.end(), 0.0);
        for (int k = 0; k < n; ++k) {
            const double* inv = inverse[k].data();
            const int lo = (*t.begin)[k], hi = (*t.end)[k];
            for (int r = 0; r < rows; ++r) {
                double x = a[i + r * t.threads][k];
                double* row = tmp.data() + size_t(r) * n;
                for (int j = lo; j < hi; ++j) row[j] += x * inv[j];
            }
        }
        for (int r = 0; r < rows; ++r) {
            double* row = tmp.data() + size_t(r) * n;
            row[i + r * t.threads] -= 1.0;
            for (int j = 0; j < n; ++j) sum += row[j] * row[j];
        }
    }
    t.sum = sum;
    return nullptr;
}

} 

double residualNorm(const Matrix& a, const Matrix& inverse, int threads) {
    const int n = static_cast<int>(a.size());
    threads = min(threads, n);
    vector<int> begin(n, 0), end(n, n);
    for (int k = 0; k < n; ++k) {
        while (begin[k] < n && inverse[k][begin[k]] == 0.0) ++begin[k];
        while (end[k] > begin[k] && inverse[k][end[k] - 1] == 0.0) --end[k];
    }
    vector<ResidualTask> tasks(threads);
    vector<pthread_t> handles(threads);
    int started = 0;

    for (int id = 0; id < threads; id++) {
        tasks[id] = {&a, &inverse, &begin, &end, id, threads, vector<double>(size_t(batch) * n)};
    }
    for (; started < threads - 1; started++) {
        if (pthread_create(&handles[started], nullptr, residualWorker, &tasks[started])) break;
    }
    for (int id = started; id < threads; id++) {
        residualWorker(&tasks[id]);
    }
    for (int id = 0; id < started; id++) {
        pthread_join(handles[id], nullptr);
    }

    double result = 0.0;
    for (const auto& t : tasks) result += t.sum;
    return sqrt(result);
}

int main(int argc, char* argv[]) try {
    int n, m, k, threads;

    if (argc < 5 || argc > 6 ||
        !readInt(argv[1], n) || !readInt(argv[2], m) ||
        !readInt(argv[3], k) || !readInt(argv[4], threads) ||
        n <= 0 || m <= 0 || k < 0 || k > 4 ||
        threads < 1 ||
        (k == 0 && argc != 6) || (k != 0 && argc != 5)) {
        cerr << "Использование: jordan n m k threads [filename], k = 0..4\n";
        return 1;
    }

    const char* filename = k == 0 ? argv[5] : nullptr;
    if (size_t(n) > SIZE_MAX / sizeof(double) / 2 / n) throw bad_alloc();
    Matrix a(n, vector<double>(n, 0.0));
    Matrix inverse(n, vector<double>(n, 0.0));

    if (!initMatrix(n, k, filename, a)) {
        cerr << "!Невозможно прочитать матрицу!";
        return 1;
    }

    printf("Матрица A:\n");
    printMatrix(a, n, n, m);

    auto start = chrono::steady_clock::now();
    int status = jordanInverse(n, a, inverse, threads);
    auto finish = chrono::steady_clock::now();
    double seconds = chrono::duration<double>(finish - start).count();

    if (status == 1) {
        cerr << "!Матрица вырождена!";
        return 2;
    }
    if (status == 2) {
        cerr << "!Невозможно создать нить!";
        return 3;
    }

    printf("Обратная матрица:\n");
    printMatrix(inverse, n, n, m);

    if (!initMatrix(n, k, filename, a)) {
        cerr << "!Невозможно прочитать матрицу!\n";
        return 1;
    }

    printf("Остаток: %.3e\n", residualNorm(a, inverse, threads));
    printf("Время: %.6f s\n", seconds);
    printf("Нити: %d\n", min(threads, n));
    return 0;
}
catch (const bad_alloc&) {
    cerr << "Недостаточно памяти для вычислений.\n";
    return 1;
}
