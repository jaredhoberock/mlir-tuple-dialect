// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt %s | mlir-opt | FileCheck %s

// A memref may be made of the tuple dialect's type variable, as of a builtin
// tuple: both are memref elements.

// CHECK-LABEL: func.func @f
// CHECK-SAME: memref<2x!tuple.poly<0>>
// CHECK-SAME: memref<2xtuple<i64, f32>>
func.func @f(%poly: memref<2x!tuple.poly<0>>, %tuple: memref<2xtuple<i64, f32>>) {
  return
}
