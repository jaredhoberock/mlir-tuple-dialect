// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt --convert-to-llvm %s | FileCheck %s

// -----
// CHECK-LABEL: llvm.func @get_single_i32
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: llvm.return
func.func @get_single_i32(%a : tuple<i32>) -> i32 {
  %res = tuple.get %a, 0 : tuple<i32> -> i32
  return %res : i32
}

// -----
// A get is the struct's `extractvalue` and a make the `insertvalue` of each
// element into an undefined struct.
// CHECK-LABEL: llvm.func @get_pair_i32_f32
// CHECK-SAME: (%[[A:.*]]: !llvm.struct<(i32, f32)>) -> !llvm.struct<(f32, i32)>
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: %[[A0:.*]] = llvm.extractvalue %[[A]][0] : !llvm.struct<(i32, f32)>
// CHECK: %[[A1:.*]] = llvm.extractvalue %[[A]][1] : !llvm.struct<(i32, f32)>
// CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(f32, i32)>
// CHECK: %[[T0:.*]] = llvm.insertvalue %[[A1]], %[[UNDEF]][0] : !llvm.struct<(f32, i32)>
// CHECK: %[[T1:.*]] = llvm.insertvalue %[[A0]], %[[T0]][1] : !llvm.struct<(f32, i32)>
// CHECK: llvm.return %[[T1]] : !llvm.struct<(f32, i32)>
func.func @get_pair_i32_f32(%a : tuple<i32,f32>) -> tuple<f32,i32> {
  %a_0 = tuple.get %a, 0 : tuple<i32,f32> -> i32
  %a_1 = tuple.get %a, 1 : tuple<i32,f32> -> f32
  %res = tuple.make(%a_1, %a_0 : f32, i32) : tuple<f32,i32>
  return %res : tuple<f32,i32>
}

// -----
// CHECK-LABEL: llvm.func @get_mixed
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: llvm.return
!MixedTuple = tuple<tuple<>, i64, tuple<f64>>
!ResultTuple = tuple<tuple<f64>, tuple<>, i64>
func.func @get_mixed(%a : !MixedTuple) -> !ResultTuple {
  %a_0 = tuple.get %a, 0 : !MixedTuple -> tuple<>
  %a_1 = tuple.get %a, 1 : !MixedTuple -> i64
  %a_2 = tuple.get %a, 2 : !MixedTuple -> tuple<f64>
  %res = tuple.make(%a_2, %a_0, %a_1 : tuple<f64>, tuple<>, i64) : !ResultTuple
  return %res : !ResultTuple
}
