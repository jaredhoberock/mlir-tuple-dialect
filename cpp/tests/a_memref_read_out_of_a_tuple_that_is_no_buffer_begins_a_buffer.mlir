// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt --pass-pipeline="builtin.module(func.func(ownership-based-buffer-deallocation{private-function-dynamic-ownership=true}),func.func(canonicalize,buffer-deallocation-simplification))" %s | FileCheck %s

// A memref read out of a tuple that is no buffer, a function's argument, has
// no origin upstream's analyses follow: the tuple flows into the memref, and
// the memref is where a buffer begins. The deallocation of the function, which
// owns another buffer, then knows the two apart and frees what it owns; were
// the tuple's result its tuple's view, the analysis would walk to the tuple,
// which is no buffer and so no terminal, and stop on an assertion.

// CHECK-LABEL: func.func private @f(
// CHECK: %[[R:[^ ]+]] = call @g()
// CHECK: %[[M:[^ ]+]] = tuple.get
// CHECK: bufferization.dealloc
// CHECK: return %[[M]]
func.func private @g() -> memref<4xf32>

func.func private @f(%x: tuple<i64, memref<4xf32>>) -> memref<4xf32> {
  %r = call @g() : () -> memref<4xf32>
  %m = tuple.get %x, 1 : tuple<i64, memref<4xf32>> -> memref<4xf32>
  return %m : memref<4xf32>
}
