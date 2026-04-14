#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * Singly linked list node storing a random double value.
 */
typedef struct Node {
    double value;
    struct Node* next;
} Node;

/**
 * Returns the current monotonic time in seconds with nanosecond precision.
 * Used for benchmarking serial vs parallel execution time.
 */
double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/**
 * Builds a linked list of N random doubles, then computes the sum of their
 * square roots using either a serial or OpenMP task-parallel traversal,
 * depending on whether the code was compiled with OpenMP support.
 *
 * Usage: ./program <N>
 *   N - number of elements in the linked list
 *
 * Compile without OpenMP:  gcc -o program program.c -lm
 * Compile with OpenMP:     gcc -fopenmp -o program program.c -lm
 */
int main(int argc, char** argv) {
    if (argc < 2) {
        printf("More than one argument is expected");
        return 1;
    }

    int N = atoi(argv[1]);
    srand(time(NULL));

    /* --- Build linked list with N random values in [0, 1] --- */
    Node* head = NULL;
    for (int i = 0; i < N; i++) {
        Node* node = malloc(sizeof(Node));
        node->value = (double)rand() / RAND_MAX;
        node->next  = head;   /* prepend: new node becomes the new head */
        head = node;
    }

    double sum = 0.0;

#ifndef _OPENMP
    /* =========================================================
     * SERIAL PATH  (compiled without -fopenmp)
     * Simple sequential traversal of the list.
     * ========================================================= */
    double start_serialt = get_time();

    for (Node* curr = head; curr; curr = curr->next)
        sum += sqrt(curr->value);

    double end_serialt = get_time();
    printf("Serial time: %f\n", end_serialt - start_serialt);

#else
    /* =========================================================
     * PARALLEL PATH  (compiled with -fopenmp)
     *
     * Strategy: divide the list into chunks of ~(N / nthreads) nodes,
     * then spawn one OpenMP task per chunk so threads can process
     * multiple chunks concurrently.  Task reduction accumulates the
     * partial sums into `sum` without explicit locking.
     * ========================================================= */
    int nthreads = omp_get_max_threads();
    int chunk    = N / nthreads;
    if (chunk < 1) chunk = 1;   /* guard against N < nthreads */

    double start_parallelt = get_time();

    #pragma omp parallel
    {
        /* Only one thread drives the task-creation loop. */
        #pragma omp single
        {
            /* task_reduction lets each task contribute a partial sum
             * that OpenMP merges automatically at the taskgroup barrier. */
            #pragma omp taskgroup task_reduction(+:sum)
            {
                Node* curr = head;

                while (curr) {
                    Node* start = curr;   /* first node of this chunk */

                    /* Advance curr by (chunk - 1) steps to find the last
                     * node of the chunk, stopping early at list end. */
                    for (int i = 0; i < chunk - 1 && curr->next; i++)
                        curr = curr->next;

                    Node* end = curr;     /* last node of this chunk */
                    curr = curr->next;    /* move to next chunk's start */

                    /* Spawn a task to sum sqrt values over [start, end]. */
                    #pragma omp task firstprivate(start, end) in_reduction(+:sum)
                    {
                        for (Node* n = start; n != end->next; n = n->next)
                            sum += sqrt(n->value);
                    }
                }
            } /* taskgroup barrier: all tasks finish, reductions merged */
        }
    }

    double end_parallelt = get_time();
    printf("Parallel time: %f\n", end_parallelt - start_parallelt);

#endif /* _OPENMP */

    printf("Sum of square roots is: %f\n", sum);

    /* --- Free all heap-allocated list nodes --- */
    while (head) {
        Node* next = head->next;
        free(head);
        head = next;
    }

    return 0;
}