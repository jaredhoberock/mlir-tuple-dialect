// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mlir/IR/BuiltinTypes.h>
#include <optional>
#include <TraitOps.hpp>
#include <TraitTypes.hpp>

#define GET_TYPEDEF_CLASSES
#include <TupleTypes.hpp.inc>

namespace mlir::tuple {

// checks that all the element types of tuple_ty have an impl for the given trait
// it not, returns the Type of the first failing element
std::optional<Type> firstElementTypeWithoutImplForTrait(TupleType tuple_ty, mlir::trait::TraitOp traitOp);

// A tuple of `arity` distinct type parameters, labelled consecutively from
// `firstLabel`. The caller owns the declaration these parameters belong to and
// says where its labels start.
inline TupleType getTupleTypeWithPolymorphicElements(MLIRContext* ctx,
                                                     unsigned int arity,
                                                     unsigned int firstLabel) {
  SmallVector<Type> elemPolys;
  for (unsigned int i = 0; i < arity; ++i) {
    elemPolys.push_back(trait::PolyType::get(ctx, firstLabel + i));
  }
  return TupleType::get(ctx, elemPolys);
}

inline bool isTupleLike(Type ty) {
  // check if ty is the symbolic !tuple.poly type
  if (isa<PolyType>(ty)) {
    return true;
  }

  // otherwise, check if ty is a concrete tuple type
  if (isa<TupleType>(ty)) {
    return true;
  }

  return false;
}

// Attaches the builtin tuple type's external interfaces: its data layout,
// whose size and alignment answers match the LLVM literal struct the tuple
// lowers to, so any data-layout query over tuple-typed IR agrees with the
// eventual lowering; and its standing as a memref element, laid out as that
// struct.
void registerTupleTypeInterfaces(MLIRContext* ctx);

} // end mlir::trait
