// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#ifndef TUPLE_OPS_TD
#define TUPLE_OPS_TD

include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/Dialect/Bufferization/IR/BufferViewFlowOpInterface.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "TraitTypes.td"
include "Tuple.td"
include "TupleConstraints.td"
include "TupleEnums.td"

def ConcreteTuple : TypeConstraint<
  CPred<"::mlir::TupleType::classof($_self)">,
  "any concrete tuple type">;

def AllOp : TupleOp<"all", [
  AutomaticAllocationScope,
  SingleBlock,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  OpAsmOpInterface
]> {
  let summary = "Logical AND of a per-element predicate over a tuple";
  let description = [{
    Executes a region once per element of the input tuple; the region takes the
    current element as a single argument and must yield an `i1`. The op returns
    the logical AND of all yielded bits. For `tuple<>`, the result is `true`.
  }];

  let arguments = (ins TupleLike:$input);
  let results = (outs I1:$result);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "$input attr-dict `:` type($input) $body";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    YieldOp bodyYield();

    FunctionType getBodyFunctionType();
    SmallVector<Type> getSuppliedTypesForIteration(unsigned int i);

    // this method succeeds only when the input tuple is a concrete TupleType
    // element types of the input tuple are still allowed to be polymorphic
    FailureOr<TupleType> getInputTupleTypeWithKnownArity() {
      if (auto tt = dyn_cast<TupleType>(getInput().getType())) {
        return success(tt);
      }
      return failure();
    }

    std::optional<unsigned> getArity() {
      auto maybeTupleOfKnownArity = getInputTupleTypeWithKnownArity();
      if (succeeded(maybeTupleOfKnownArity)) return maybeTupleOfKnownArity->size();
      return std::nullopt;
    }

    LogicalResult verifySymbolUsesWithKnownArity(ModuleOp module, unsigned arity);
    LogicalResult verifySymbolUsesWithUnknownArity(ModuleOp module);

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Allow the dialect prefix to be omitted.
    static StringRef getDefaultDialect() { return "tuple"; }
  }];
}

def AppendOp : TupleOp<"append", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>
]> {
  let summary = "Append a element to the end of a tuple";
  let description = [{
    Creates a new `tuple` value from an existing `tuple` and element to append.
  }];

  let arguments = (ins TupleLike:$tuple, AnyType:$element);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$tuple `,` $element `:` type($tuple) `,` type($element) `->` type($result) attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static FailureOr<Type> inferResultType(Type tupleTy, Type elementTy, function_ref<InFlightDiagnostic()> errFn = nullptr);
  }];
}

def CatOp : TupleOp<"cat", [Pure]> {
  let summary = "Concatenate two tuples (binary cat)";
  let description = [{
    Produces a tuple whose elements are the elements of `lhs` followed by the
    elements of `rhs`.
  }];

  let arguments = (ins TupleLike:$lhs, TupleLike:$rhs);
  let results   = (outs TupleLike:$result);

  let assemblyFormat = "$lhs `,` $rhs `:` type($lhs) `,` type($rhs) `->` type($result) attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static FailureOr<Type> inferResultType(Type lhsTy, Type rhsTy, llvm::function_ref<InFlightDiagnostic()> errFn = nullptr);
  }];

}

def CmpOp : TupleOp<"cmp", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Compare two `tuple` values.";
  let description = [{
    Compares two tuple values elementwise with a comparison predicate, under
    the trait `trait` names: each element pair is compared by that trait's
    member of the predicate's name (`eq`, `ne`, `lt`, `le`, `gt`, `ge`). The
    op compares under the trait it names and no other; the claims operand,
    where present, holds one claim of that trait per element position.

    ```mlir
    %res = tuple.cmp eq @PartialEq, %x, %y : tuple<i32>, tuple<i32>
    ```
  }];

  let arguments = (ins
    CmpPredicateAttr:$predicate,
    FlatSymbolRefAttr:$trait,
    TupleLike:$lhs,
    TupleLike:$rhs,
    Optional<AnyType>:$claims
  );

  let results = (outs I1);

  let builders = [
    // without claims; the generated builders cover the with-claims form
    OpBuilder<(ins "CmpPredicate":$predicate, "FlatSymbolRefAttr":$trait,
                   "Value":$lhs, "Value":$rhs), [{
      build($_builder, $_state,
            CmpPredicateAttr::get($_builder.getContext(), predicate), trait,
            lhs, rhs, /*claims=*/Value{});
    }]>
  ];

  let extraClassDeclaration = [{
    FailureOr<std::optional<unsigned>> verifyArity(llvm::function_ref<InFlightDiagnostic()> err = nullptr);

    std::optional<unsigned> getArity() {
      auto maybeArity = verifyArity();
      if (succeeded(maybeArity)) return *maybeArity;
      return std::nullopt;
    }

    bool hasClaimsOperand() { return (bool)getClaims(); }

    FailureOr<std::pair<TupleType,TupleType>> getMonomorphicTupleOperandTypes() {
      TupleType L = dyn_cast<TupleType>(getLhs().getType());
      TupleType R = dyn_cast<TupleType>(getRhs().getType());
      if (!L || !R)
        return failure();
      if (!trait::isMonomorphicType(L) || !trait::isMonomorphicType(R))
        return failure();
      return std::make_pair(L,R);
    }

    FailureOr<mlir::trait::TraitOp> getTrait(llvm::function_ref<InFlightDiagnostic()> err = nullptr);

    /// The trait this op compares under, the one it names.
    FlatSymbolRefAttr getTraitRefAttr() { return getTraitAttr(); }

    /// The name of the member of the trait this op compares under that its
    /// predicate compares by, the predicate's own name.
    StringRef getMemberName();

    /// The claims operand's type while `mapper`, which maps this op's trait
    /// across tuple elements, has not been resolved: the projection of
    /// `Claims` from `mapper` applied to these two tuple operands.
    Type getMapperClaimsProjection(FlatSymbolRefAttr mapper);
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def DropLastOp : TupleOp<"drop_last", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>,
]> {
  let summary = "Remove the last element from a tuple";
  let description = [{
    Creates a new tuple containing all but the last element of the input tuple.
    The input tuple must have at least one element.
  }];

  let arguments = (ins TupleLike:$input);
  let results = (outs TupleLike:$result);

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static FailureOr<Type> inferResultType(Type inputTy, function_ref<InFlightDiagnostic()> errFn = nullptr);
  }];
}

def ExclusiveScanOp : TupleOp<"exclusive_scan", [
  AutomaticAllocationScope,
  SingleBlock,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  OpAsmOpInterface
]> {
  let summary = "Exclusive scan over tuple elements";
  let description = [{
    `tuple.exclusive_scan` performs an exclusive scan over the input tuple.
    The body takes `(accumulator, element)` and yields the next accumulator.

    Returns a tuple with arity = input_arity + 1, containing:
    - Position 0: the init value
    - Position i: the accumulator after processing elements 0..i-1
    - Position N: the final accumulator after all elements

    Example with multiply and init=1 over (2, 3, 5):
    - result = (1, 2, 6, 30)
  }];

  let arguments = (ins TupleLike:$input, AnyType:$init);
  let results = (outs TupleLike:$result);
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    FailureOr<TupleType> getInputTupleTypeWithKnownArity(function_ref<InFlightDiagnostic()> errFn = nullptr) {
      if (auto tt = dyn_cast<TupleType>(getInput().getType()))
        return tt;
      if (errFn) errFn() << "input tuple must be TupleType";
      return failure();
    }

    std::optional<unsigned> getInputArity() {
      auto maybeTupleTy = getInputTupleTypeWithKnownArity();
      if (succeeded(maybeTupleTy)) return maybeTupleTy->size();
      return std::nullopt;
    }

    LogicalResult verifySymbolUsesWithKnownArity(ModuleOp module, unsigned arity);
    LogicalResult verifySymbolUsesWithUnknownArity(ModuleOp module);

    bool inputTypeIsTupleType() {
      return succeeded(getInputTupleTypeWithKnownArity());
    }

    YieldOp bodyYield();

    FunctionType getBodyFunctionType();
    SmallVector<Type> getSuppliedTypesForIteration(unsigned i, Type accumulatorType);

    FailureOr<trait::SpecializationMap> buildSubstitutionForIteration(
        unsigned i,
        Type accumulatorType,
        function_ref<InFlightDiagnostic()> errFn = nullptr);

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Allow the dialect prefix to be omitted.
    static StringRef getDefaultDialect() { return "tuple"; }
  }];

  let assemblyFormat = "$input `,` $init attr-dict `:` type($input) `,` type($init) `->` type($result) $body";
  let hasVerifier = 1;
}

def FlattenOp : TupleOp<"flatten", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>,
]> {
  let summary = "One-level flattening of a tuple of tuples";
  let description = [{
    `tuple.flatten` performs a shallow flatten of a single tuple of tuples.
    The result is the concatenation of all the outer tuple elements.
  }];

  let arguments = (ins TupleLike:$input);
  let results = (outs TupleLike:$result);
  
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static FailureOr<TupleType> inferKnownArityResultType(Type inputTy, MLIRContext *ctx, function_ref<InFlightDiagnostic()> errFn = nullptr);
  }];
}

// XXX TODO tuple.flat_map should probably be variadic like tuple.map
def FlatMapOp : TupleOp<"flat_map", [
  AutomaticAllocationScope,
  SingleBlock,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  OpAsmOpInterface
]> {
  let summary = "Map each element to a tuple and concatenate the results";
  let description = [{
    `tuple.flat_map` executes a region once per element of the input tuple.
    The region takes the current element as its single block argument and must
    yield a tuple-like value. The result is the concatenation of all yielded
    tuples in left-to-right order. For `tuple<>`, the result is `tuple<>`.
  }];

  let arguments = (ins TupleLike:$input);
  let results = (outs TupleLike:$result);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result) $body";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    YieldOp bodyYield();

    FunctionType getBodyFunctionType();
    SmallVector<Type> getSuppliedTypesForIteration(unsigned int i);

    // this method succeeds only when the input tuple is a concrete TupleType
    // element types of the input tuple are still allowed to be polymorphic
    FailureOr<TupleType> getInputTupleTypeWithKnownArity(function_ref<InFlightDiagnostic()> errFn = nullptr) {
      if (auto tt = dyn_cast<TupleType>(getInput().getType()))
        return success(tt);
      if (errFn) errFn() << "tuple must be TupleType";
      return failure();
    }

    std::optional<unsigned> getArity() {
      auto maybeTupleOfKnownArity = getInputTupleTypeWithKnownArity();
      if (succeeded(maybeTupleOfKnownArity)) return maybeTupleOfKnownArity->size();
      return std::nullopt;
    }

    LogicalResult verifySymbolUsesWithKnownArity(ModuleOp module, unsigned arity);
    LogicalResult verifySymbolUsesWithUnknownArity(ModuleOp module);

    FailureOr<trait::SpecializationMap> buildSubstitutionForIteration(
        unsigned int i,
        function_ref<InFlightDiagnostic()> errFn = nullptr);

    // used by FlatMapOpLowering to compute the result type of the intermediate tuple.map op
    FailureOr<Type> inferIntermediateMapType(function_ref<InFlightDiagnostic()> errFn = nullptr);

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Allow the dialect prefix to be omitted.
    static StringRef getDefaultDialect() { return "tuple"; }
  }];
}

def DowncastOp : TupleOp<"downcast", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Downcast !trait.poly to !tuple.poly given a tuple-structure claim";
  let description = [{
    Performs one identity-preserving substitution from a generic
    trait-polymorphic type into tuple-polymorphic form, justified by a
    claim of the tuple-structure trait: the trait tagged
    `tuple.impl_generator = "tuple"`, whatever it is named.

    Example:
```mlir
    // %claim: !trait.claim<@Tuple[!T]>
    %tuple = tuple.downcast %value, %claim
      : !T, !trait.claim<@Tuple[!T]> -> !tuple.poly<!T>
```
  }];

  let arguments = (ins AnyType:$value, ClaimType:$claim);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$value `,` $claim attr-dict `:` type($value) `,` type($claim) `->` type($result)";
  let hasVerifier = 1;
}

def FoldlOp : TupleOp<"foldl", [
  AutomaticAllocationScope,
  SingleBlock,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  OpAsmOpInterface
]> {
  let summary = "Accumulate a state left to right across tuple elements";
  let description = [{
    `tuple.foldl` executes a region sequentially on each element of tuple
    while accumulating a state. The final state is returned as the result of
    the `tuple.foldl`.
  }];

  let arguments = (ins AnyType:$init, Variadic<AnyType>:$inputs);
  let results = (outs AnyType:$result);
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    FailureOr<std::optional<unsigned>> verifyArity(llvm::function_ref<InFlightDiagnostic()> err = nullptr);

    std::optional<unsigned> getArity() {
      auto maybeArity = verifyArity();
      if (succeeded(maybeArity)) return *maybeArity;
      return std::nullopt;
    }

    LogicalResult verifySymbolUsesWithKnownArity(ModuleOp module, unsigned arity);
    LogicalResult verifySymbolUsesWithUnknownArity(ModuleOp module);

    trait::SpecializationMap buildSubstitutionForIteration(unsigned int i, Type resultTypeOfPreviousIteration);

    // this method succeeds only when each input tuple is a concrete TupleType
    // the element types of each input tuple are still allowed to be polymorphic
    FailureOr<SmallVector<TupleType>> getInputTypesAsTupleTypes() {
      SmallVector<TupleType> tupleTypes;
      tupleTypes.reserve(getInputs().size());
      for (Value v : getInputs()) {
        if (auto tt = dyn_cast<TupleType>(v.getType())) {
          tupleTypes.push_back(tt);
        } else {
          return failure();
        }
      }
      return tupleTypes;
    }

    bool inputTypesAreTupleTypes() {
      return succeeded(getInputTypesAsTupleTypes());
    }

    YieldOp bodyYield();

    FunctionType getBodyFunctionType();
    SmallVector<Type> getSuppliedTypesForIteration(unsigned int i, Type resultTypeOfPreviousIteration);

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Allow the dialect prefix to be omitted.
    static StringRef getDefaultDialect() { return "tuple"; }
  }];

  let assemblyFormat = "$init `,` $inputs attr-dict `:` type($init) `,` type($inputs) `->` type($result) $body";
  let hasVerifier = 1;
}

def GetOp : TupleOp<"get", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>,
  DeclareOpInterfaceMethods<BufferViewFlowOpInterface, ["mayBeTerminalBuffer"]>
]> {
  let summary = "Extract an element from a tuple";
  let description = [{
    `tuple.get` extracts the element at the given index from the input
    `tuple`. The index must be an integer attribute, and the result type is
    the type of the element at that index.

    Its tuple flows into its result (`BufferViewFlowOpInterface`): a buffer
    read out of a tuple is the buffer `tuple.make` put in, to bufferization's
    analyses. Where the tuple is no buffer, its result may be where a buffer
    begins: the tuple came from where the analyses do not see, such as a
    function's argument or a call's result.
  }];

  let arguments = (ins ConcreteTuple:$tuple, IndexAttr:$index);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$tuple `,` $index `:` type($tuple) `->` type($result) attr-dict";

  let hasVerifier = 1;
  let hasFolder = 1;

  let extraClassDeclaration = [{
    TupleType getTupleType() {
      return cast<TupleType>(getOperand().getType());
    }
  }];

  let builders = [
    OpBuilder<(ins "Value":$tuple, "int64_t":$index), [{
      auto tupleTy = cast<TupleType>(tuple.getType());
      auto resultTy = tupleTy.getType(index);
      auto indexAttr = $_builder.getIndexAttr(index);
      build($_builder, $_state, resultTy, tuple, indexAttr);
    }]>
  ];
}

def LastOp : TupleOp<"last", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>
]> {
  let summary = "Extract the last element from a tuple";
  let description = [{
    Extracts the last element from a non-empty tuple.
  }];

  let arguments = (ins TupleLike:$input);
  let results = (outs AnyType:$result);

  let extraClassDeclaration = [{
    static FailureOr<Type> inferResultType(Type inputTy, function_ref<InFlightDiagnostic()> errFn = nullptr);
  }];

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def MakeOp : TupleOp<"make", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface, ["refineReturnTypes"]>,
  DeclareOpInterfaceMethods<BufferViewFlowOpInterface>
]> {
  let summary = "Construct a tuple value";
  let description = [{
    Packs operands into a `tuple<...>`.

    Each element flows into the result (`BufferViewFlowOpInterface`), whatever
    its type: a buffer put into a tuple is one buffer with what `tuple.get`
    reads back out of it, to bufferization's analyses.
  }];

  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs AnyType:$result);

  // optional parens around operands, then a single `: <result-type>`
  let assemblyFormat = "attr-dict (`(` $elements^ `:` type($elements) `)`)? `:` type($result)";

  let hasVerifier = 1;
}

def ConstantOp : TupleOp<"constant", [
  ConstantLike,
  Pure
]> {
  let summary = "A constant tuple value";
  let description = [{
    A constant-like tuple whose `value` is an array attribute holding one element
    attribute per tuple element, in order: a typed scalar attribute for a scalar
    element, its type the element's; and a nested array attribute for a nested
    tuple, recursively. The value mirrors the struct tree the tuple lowers to,
    the shape an LLVM struct constant takes. No element is poison: a tuple with
    a poison component is a `tuple.make` of it.

    Example:
        %c = tuple.constant([1 : i64, 2 : i64]) : tuple<i64, i64>
  }];

  let arguments = (ins ArrayAttr:$value);
  let results = (outs ConcreteTuple:$result);

  let assemblyFormat = "`(` $value `)` `:` type($result) attr-dict";

  let hasVerifier = 1;
  let hasFolder = 1;

  let extraClassDeclaration = [{
    /// Whether a `tuple.constant` of `type` holding `value` verifies: the one
    /// test of what the op represents, which its verifier applies.
    static bool isBuildableWith(Attribute value, Type type);
  }];
}

def MapOp : TupleOp<"map", [
  AutomaticAllocationScope,
  SingleBlock,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  OpAsmOpInterface
]> {
  let summary = "Execute a region elementwise across tuples";
  let description = [{
    `tuple.map` executes a region elementwise across multiple input tuples.
    All input tuples must have the same arity. The region contains a single
    block with one argument per tuple element position.
  }];

  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyType:$result);
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    FailureOr<std::optional<unsigned>> verifyArity(llvm::function_ref<InFlightDiagnostic()> err = nullptr);

    std::optional<unsigned> getArity() {
      auto maybeArity = verifyArity();
      if (succeeded(maybeArity)) return *maybeArity;
      return std::nullopt;
    }

    LogicalResult verifySymbolUsesWithKnownArity(ModuleOp module, unsigned arity);
    LogicalResult verifySymbolUsesWithUnknownArity();

    FailureOr<trait::SpecializationMap> buildSubstitutionForIteration(
        unsigned int i,
        function_ref<InFlightDiagnostic()> errFn = nullptr);

    // this method succeeds only when each input tuple is a concrete TupleType
    // the element types of each input tuple are still allowed to be polymorphic
    FailureOr<SmallVector<TupleType>> getInputTypesAsTupleTypes() {
      SmallVector<TupleType> tupleTypes;
      tupleTypes.reserve(getInputs().size());
      for (Value v : getInputs()) {
        if (auto tt = dyn_cast<TupleType>(v.getType())) {
          tupleTypes.push_back(tt);
        } else {
          return failure();
        }
      }
      return tupleTypes;
    }

    bool inputTypesAreTupleTypes() {
      return succeeded(getInputTypesAsTupleTypes());
    }

    // returns the concrete TupleType of the result
    // only valid in the known-arity case
    TupleType getResultTupleType() {
      assert(getArity() && "getResultTupleType called when arity is unknown");
      return cast<TupleType>(getResult().getType());
    }

    YieldOp bodyYield();

    FunctionType getBodyFunctionType();
    SmallVector<Type> getSuppliedTypesForIteration(unsigned int i);

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Allow the dialect prefix to be omitted.
    static StringRef getDefaultDialect() { return "tuple"; }
  }];

  let assemblyFormat = "$inputs attr-dict `:` type($inputs) `->` type($result) $body";
  let hasVerifier = 1;
}

def YieldOp : TupleOp<"yield", [
  ParentOneOf<["AllOp","ExclusiveScanOp","FlatMapOp","FoldlOp","MapOp"]>,
  Pure,
  ReturnLike,
  Terminator
]> {
  let summary = "Yield operation for `tuple.map`";
  let description = [{
    `tuple.yield` yields a single value from a region within a tuple operation.
    This is used as the terminator for regions like those in `tuple.map`.
  }];

  let arguments = (ins AnyType:$result);
  let assemblyFormat = "attr-dict $result `:` type($result)";
}

#endif // TUPLE_OPS_TD
