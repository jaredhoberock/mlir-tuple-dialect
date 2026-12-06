// RUN: mlir-opt --convert-to-llvm %s | FileCheck %s

// An atomic store of a tuple wider than any atomic access: upstream's memref
// lowering refuses it, and the conversion leaves the store as it stands rather
// than rebuilding it around a lowered operand it cannot take. @force names the
// tuple dialect before the first memref of tuples is parsed.

// CHECK-LABEL: llvm.func @f
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] atomic syncscope("device") monotonic : memref<?xtuple<f32, i64>>
func.func private @force(!tuple.poly<0>)
func.func @f(%m: memref<?xtuple<f32, i64>>, %i: index, %x: tuple<f32, i64>) {
  memref.store %x, %m[%i] atomic syncscope("device") monotonic : memref<?xtuple<f32, i64>>
  return
}
