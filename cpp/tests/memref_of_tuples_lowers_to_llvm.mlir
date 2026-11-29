// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt --convert-to-llvm %s | FileCheck %s

// Memory holds a tuple: a memref's element may be one, and upstream's memref
// lowering stores and loads it as the LLVM struct the tuple lowers to, one
// element after the next. The statement is attached when the tuple dialect
// loads, as the tuple's layout is, so @force names the dialect before the first
// memref of tuples is parsed.

// CHECK-LABEL: llvm.func @swap_into
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, i64)>
// CHECK: llvm.store %{{.*}}, %{{.*}} : !llvm.struct<(f32, i64)>, !llvm.ptr
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> !llvm.struct<(f32, i64)>
func.func private @force(!tuple.poly<0>)
func.func @swap_into(%m: memref<?xtuple<f32, i64>>, %i: index, %j: index,
                     %x: f32, %n: i64) -> tuple<f32, i64> {
  %t = tuple.make(%x, %n : f32, i64) : tuple<f32, i64>
  memref.store %t, %m[%i] : memref<?xtuple<f32, i64>>
  %u = memref.load %m[%j] : memref<?xtuple<f32, i64>>
  return %u : tuple<f32, i64>
}
