#include "functions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

struct ResidualTask {
    const Matrix* a;
    const Matrix* inverse;
    int id;
    int threads;
    double sum = 0.0;
};

void* residualWorker(void* pointer) {
    ResidualTask& t = *static_cast<ResidualTask*>(pointer);
    const Matrix& a = *t.a;
    const Matrix& inverse = *t.inverse;
    const int n = static_cast<int>(a.size());
    vector<double> row(n);

    for (int i = t.id; i < n; i += t.threads) {
        fill(row.begin(), row.end(), 0.0);
        for (int k = 0; k < n; k++) {
            const double aik = a[i][k];
            const double* inv = inverse[k].data();
            for (int j = 0; j < n; j++) {
                row[j] += aik * inv[j];
            }
        }
        row[i] -= 1.0;
        for (int j = 0; j < n; j++) {
            t.sum += row[j] * row[j];
        }
    }
    return nullptr;
}

}  // namespace

double residualNorm(const Matrix& a, const Matrix& inverse, int threads) {
    vector<ResidualTask> tasks(threads);
    vector<pthread_t> handles(threads);
    int started = 0;

    for (int id = 0; id < threads; id++) {
        tasks[id] = {&a, &inverse, id, threads, 0.0};
    }
    for (; started < threads - 1; started++) {  // последний кусок считает main
        if (pthread_create(&handles[started], nullptr, residualWorker, &tasks[started])) break;
    }
    for (int id = started; id < threads; id++) {  // если поток не создался - досчитаем сами
        residualWorker(&tasks[id]);
    }
    for (int id = 0; id < started; id++) {
        pthread_join(handles[id], nullptr);
    }

    double result = 0.0;
    for (const auto& t : tasks) result += t.sum;
    return sqrt(result);
}

int main(int argc, char* argv[]) {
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

    printf("Обратная матрицу:\n");
    printMatrix(inverse, n, n, m);

    if (!initMatrix(n, k, filename, a)) {
        cerr << "!Невозможно прочитать матрицу!\n";
        return 1;
    }

    printf("Остаток: %.3e\n", residualNorm(a, inverse, threads));
    printf("Время: %.6f s\n", seconds);
    printf("Нити: %d\n", threads);
    return 0;
}
