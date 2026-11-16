// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt --pass-pipeline="builtin.module(func.func(optimize-allocation-liveness))" %s | FileCheck %s

// A buffer put into a tuple and read back out of it is one buffer to upstream's
// buffer view flow: tuple.make carries each element into its result, and
// tuple.get is a view of its tuple. So the free of an allocation follows the
// last read of what a tuple gives back of it, whatever the tuple's other
// elements are.

// CHECK-LABEL: func.func @read_back_out
// CHECK: tuple.make
// CHECK: tuple.get
// CHECK: call @use
// CHECK-NEXT: memref.dealloc
func.func private @use(memref<4xf32>)
func.func @read_back_out(%n: i64) {
  %a = memref.alloc() : memref<4xf32>
  %t = tuple.make(%n, %a : i64, memref<4xf32>) : tuple<i64, memref<4xf32>>
  %m = tuple.get %t, 1 : tuple<i64, memref<4xf32>> -> memref<4xf32>
  func.call @use(%m) : (memref<4xf32>) -> ()
  memref.dealloc %a : memref<4xf32>
  return
}
