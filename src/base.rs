use crate::edge::{transport_law, Delivery, Edge, EdgeData, EVENT_THRESHOLD, WAVE_SPEED};
use crate::math::float::{DType, Float, MathError, BF16, F16, F32, F64};
use crate::math::helpers::MathOps;
use crate::memory::NodeMemory;
use crate::node::{Node, NodeError};
use crate::propagation::{PropagationError, Signals};
use crate::routing::RoutingError;
use crate::scratch::arena::ScratchMark;
use crate::scratch::carve::CarveError;
use crate::scratch::descriptor::{DescSizes, ScratchDesc};
use crate::scratch::helpers::{PoolCarveReport, ScratchArena};
use crate::scratch::typed::Buf;
use crate::signal::{Meta, Mode, NodeId, Signal, Tick};
use crate::tensor::helpers::TensorOps;
use crate::tensor::tensor_core::TensorView;

pub struct Base<'a, T> {
    scratch: ScratchArena<'a>,
    math: MathOps<T>,
    activations: crate::activations::ActivationOps<T>,
    initializers: crate::initializers::InitializerOps<T>,
    tensor: TensorOps<T>,
}

impl<'a, T: Float> Base<'a, T> {
    pub fn new(storage: &'a mut [u8]) -> Self {
        Self {
            scratch: ScratchArena::new(storage),
            math: MathOps::new(),
            activations: crate::activations::ActivationOps::new(),
            initializers: crate::initializers::InitializerOps::new(),
            tensor: TensorOps::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.scratch.capacity()
    }

    pub fn used(&self) -> usize {
        self.scratch.used()
    }

    pub fn remaining(&self) -> usize {
        self.scratch.remaining()
    }

    pub fn carve(&mut self, len: usize) -> Result<&'a mut [T], CarveError> {
        self.scratch.carve::<T>(len)
    }

    pub fn mark(&self) -> ScratchMark {
        self.scratch.mark()
    }

    /// # Safety
    /// `mark` must belong to this arena and identify a valid allocation boundary.
    /// No live references or pointers may access storage reclaimed by the release.
    pub unsafe fn release(&mut self, mark: ScratchMark) -> Result<(), CarveError> {
        self.scratch.release(mark)
    }

    pub fn desc(&mut self, sizes: &DescSizes) -> Result<ScratchDesc<'a, T>, CarveError> {
        self.scratch.desc::<T>(sizes)
    }

    pub fn desc_zeroed(&self) -> DescSizes {
        DescSizes::zeroed()
    }

    pub fn desc_total(&self, sizes: &DescSizes) -> Result<usize, CarveError> {
        sizes.total()
    }

    pub fn desc_from_sizes(
        &self,
        storage: &'a mut [T],
        sizes: &DescSizes,
    ) -> Result<ScratchDesc<'a, T>, CarveError> {
        ScratchDesc::from_sizes(storage, sizes)
    }

    pub fn desc_new(&self, regions: [&'a mut [T]; 8]) -> ScratchDesc<'a, T> {
        ScratchDesc::new(regions)
    }

    pub fn desc_zero(&self, desc: &mut ScratchDesc<'a, T>, zero: T)
    where
        T: Copy,
    {
        desc.zero(zero);
    }

    pub fn typed_buf(&mut self, len: usize) -> Result<Buf<'a, T>, MathError> {
        let carve = self.scratch.carve_typed::<T>(len)?;
        crate::math::float::carve_buffer::<T>(carve)
    }

    pub fn carve_bytes(
        &mut self,
        size: usize,
        alignment: usize,
    ) -> Result<&'a mut [u8], CarveError> {
        self.scratch.carve_bytes(size, alignment)
    }

    pub fn buf(&mut self, len: usize) -> Result<Buf<'a, T>, CarveError> {
        self.scratch.buf::<T>(len)
    }

    pub fn footprint(&self, sizes: &DescSizes) -> Result<usize, CarveError> {
        self.scratch.footprint::<T>(sizes)
    }

    pub fn needed(&self, len: usize) -> Result<usize, CarveError> {
        self.scratch.needed::<T>(len)
    }

    pub fn matrix_footprint(&self, rows: usize, cols: usize) -> Result<usize, CarveError> {
        self.scratch.matrix_footprint::<T>(rows, cols)
    }

    pub fn vector_footprint(&self, len: usize) -> Result<usize, CarveError> {
        self.scratch.vector_footprint::<T>(len)
    }

    pub fn slice_footprint(&self, slice: &[T]) -> Result<usize, CarveError> {
        self.scratch.slice_footprint::<T>(slice)
    }

    pub fn split_take(&mut self, len: usize) -> Result<(usize, usize, usize), CarveError> {
        self.scratch.split_take::<T>(len)
    }

    pub fn divest_typed(&mut self, len: usize) -> Result<usize, CarveError> {
        self.scratch.divest_typed::<T>(len)
    }

    pub fn split_scan(&self, at: usize, tail: usize, middle: usize) -> Result<usize, CarveError> {
        self.scratch.split_scan(at, tail, middle)
    }

    pub fn layout_scan(
        &self,
        stack: usize,
        heap: usize,
        slot_size: usize,
        alignment: usize,
    ) -> Result<(usize, usize, usize, usize), CarveError> {
        self.scratch.layout_scan(stack, heap, slot_size, alignment)
    }

    /// # Safety
    /// The storage carved for `T` must contain valid initialized `T` values, including
    /// for zero-sized types. `len * size_of::<T>()` must be representable, and `classes`
    /// must remain valid and immutable while the pool is in use. No live aliases may
    /// access any reclaimed storage.
    pub unsafe fn pool_carve(
        &mut self,
        classes: &'a [usize],
        len: usize,
    ) -> Result<PoolCarveReport, CarveError> {
        self.scratch.pool_carve::<T>(classes, len)
    }

    pub fn slot_carve(
        &mut self,
        slot_count: usize,
    ) -> Result<(usize, usize, usize, usize, usize), CarveError> {
        self.scratch.slot_carve::<T>(slot_count)
    }

    pub fn log_bytes(
        &mut self,
        capacity: usize,
        bytes: &[u8],
    ) -> Result<(usize, usize), CarveError> {
        self.scratch.log_bytes(capacity, bytes)
    }

    pub fn gate_closed(&self) -> bool {
        self.scratch.gate_closed()
    }

    /// # Safety
    /// This implementation uses a disabled allocation gate and imposes no extra
    /// requirements on the caller; no returned pointer can be dereferenced or freed.
    pub unsafe fn allocation_test(&self, size: usize, alignment: usize) -> (Option<usize>, bool) {
        self.scratch.allocation_test(size, alignment)
    }

    /// # Safety
    /// `data` must contain at least one initialized element. The slice must remain
    /// exclusively accessible during the call, including through any raw aliases.
    pub unsafe fn front_back(&mut self, data: &'a mut [T]) -> (T, T) {
        self.scratch.front_back::<T>(data)
    }

    /// # Safety
    /// The carved storage must be valid for initialized values of `T`.
    /// `len * size_of::<T>()` must be representable. No live references or pointers
    /// may access the storage reclaimed when the frame is released.
    pub unsafe fn frame_carve(&mut self, len: usize) -> Result<(ScratchMark, usize), CarveError>
    where
        T: 'a,
    {
        self.scratch.frame_carve::<T>(len)
    }

    /// # Safety
    /// `bytes` must identify a valid allocation boundary in this arena. No live
    /// references or pointers may access storage reclaimed at or above that boundary.
    pub unsafe fn reuse_marked(&mut self, bytes: usize) -> Result<usize, CarveError> {
        self.scratch.reuse_marked(bytes)
    }

    /// # Safety
    /// No live references or pointers may access any storage reclaimed by the last
    /// reuse operation or subsequently allocated from that region.
    pub unsafe fn reuse_last(&mut self) -> Result<usize, CarveError> {
        self.scratch.reuse_last()
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reuse_reset(&mut self) -> Result<usize, CarveError> {
        self.scratch.reuse_reset()
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reset(&mut self) {
        self.scratch.reset();
    }

    pub fn abs(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.abs(&mut buffer)
    }

    pub fn recip(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.recip(&mut buffer)
    }

    pub fn ldexp(&self, data: &'a mut [T], exponent: i32) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.ldexp(&mut buffer, exponent)
    }

    pub fn exp(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.exp(&mut buffer)
    }

    pub fn ln(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.ln(&mut buffer)
    }

    pub fn sqrt(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.sqrt(&mut buffer)
    }

    pub fn sin(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.sin(&mut buffer)
    }

    pub fn cos(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.cos(&mut buffer)
    }

    pub fn tanh(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.tanh(&mut buffer)
    }

    pub fn relu(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.relu(&mut buffer)
    }

    pub fn sigmoid(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.sigmoid(&mut buffer)
    }

    pub fn round(&self, data: &'a mut [T]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.round(&mut buffer)
    }

    pub fn pow(&self, data: &'a mut [T], exponent: T) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.pow(&mut buffer, exponent)
    }

    pub fn convert<U: Float>(
        &self,
        source: &'a mut [T],
        target: &'a mut [U],
    ) -> Result<usize, MathError> {
        let source_buf = Buf::from_slice(source);
        let mut target_buf = Buf::from_slice(target);
        self.math.convert_into(&source_buf, &mut target_buf)
    }

    pub fn floor_f32(&self, data: &'a mut [F32]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.floor_f32(&mut buffer)
    }

    pub fn floor_f64(&self, data: &'a mut [F64]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.floor_f64(&mut buffer)
    }

    pub fn floor_f16(&self, data: &'a mut [F16]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.floor_f16(&mut buffer)
    }

    pub fn floor_bf16(&self, data: &'a mut [BF16]) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.floor_bf16(&mut buffer)
    }

    pub fn recip_into(&self, source: &'a mut [T], target: &'a mut [T]) -> Result<usize, MathError> {
        let source_buf = Buf::from_slice(source);
        let mut target_buf = Buf::from_slice(target);
        self.math.recip_into(&source_buf, &mut target_buf)
    }

    pub fn add_into(&self, left: &'a mut [T], right: &'a mut [T]) -> Result<usize, MathError> {
        let mut left_buf = Buf::from_slice(left);
        let right_buf = Buf::from_slice(right);
        self.math.binary_add(&mut left_buf, &right_buf)
    }

    pub fn clamp(&self, data: &'a mut [T], low: T, high: T) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.math.clamp(&mut buffer, low, high)
    }

    pub fn dtype_info(&self, dtype: DType) -> (usize, u32, u32, i32) {
        crate::math::helpers::dtype_info(dtype)
    }

    pub fn dtype_scan(&self, dtype: DType, word: u64) -> (u64, u64, u64, u64, u64) {
        crate::math::helpers::dtype_scan(dtype, word)
    }

    pub fn activation(
        &self,
        kind: crate::activations::ActivationKind,
        data: &'a mut [T],
    ) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.activations.apply(kind, &mut buffer)
    }

    pub fn activation_rows(
        &self,
        kind: crate::activations::ActivationKind,
        data: &'a mut [T],
        rows: usize,
    ) -> Result<usize, MathError> {
        let mut buffer = Buf::from_slice(data);
        self.activations.apply_rows(kind, &mut buffer, rows)
    }

    pub fn apply_one(&self, kind: crate::activations::ActivationKind, value: T) -> T {
        kind.apply(value)
    }

    pub fn validate(
        &self,
        kind: crate::activations::ActivationKind,
        data: &'a mut [T],
    ) -> Result<usize, MathError> {
        let buffer = Buf::from_slice(data);
        self.activations.validate(kind, &buffer)
    }

    pub fn initialize(
        &self,
        layers: &[usize],
        weights: &'a mut [T],
        biases: &'a mut [T],
        kind: crate::initializers::InitKind<T>,
        seed: u64,
    ) -> Result<(), crate::initializers::InitError> {
        let mut weights_buf = Buf::from_slice(weights);
        let mut biases_buf = Buf::from_slice(biases);
        self.initializers
            .initialize(layers, &mut weights_buf, &mut biases_buf, kind, seed)
    }

    pub fn init_zeros(
        &self,
        layers: &[usize],
        weights: &'a mut [T],
        biases: &'a mut [T],
    ) -> Result<(), crate::initializers::InitError> {
        let mut weights_buf = Buf::from_slice(weights);
        let mut biases_buf = Buf::from_slice(biases);
        self.initializers
            .initialize_zeros(layers, &mut weights_buf, &mut biases_buf)
    }

    pub fn init_he_uniform(
        &self,
        layers: &[usize],
        weights: &'a mut [T],
        biases: &'a mut [T],
        seed: u64,
    ) -> Result<(), crate::initializers::InitError> {
        let mut weights_buf = Buf::from_slice(weights);
        let mut biases_buf = Buf::from_slice(biases);
        self.initializers
            .initialize_he_uniform(layers, &mut weights_buf, &mut biases_buf, seed)
    }

    pub fn init_constant(
        &self,
        layers: &[usize],
        weights: &'a mut [T],
        biases: &'a mut [T],
        value: T,
    ) -> Result<(), crate::initializers::InitError> {
        let mut weights_buf = Buf::from_slice(weights);
        let mut biases_buf = Buf::from_slice(biases);
        self.initializers
            .initialize_constant(layers, &mut weights_buf, &mut biases_buf, value)
    }

    pub fn fill(&self, shape: [usize; 5], value: T, data: &'a mut [T]) {
        let mut view = TensorView { data, shape };
        self.tensor.fill(&mut view, value);
    }

    pub fn tensor_scale(&self, shape: [usize; 5], scale: T, data: &'a mut [T]) {
        let mut view = TensorView { data, shape };
        self.tensor.scale(&mut view, scale);
    }

    pub fn tensor_add(&self, shape: [usize; 5], dst: &'a mut [T], src: &'a mut [T]) -> bool {
        let mut dst_view = TensorView { data: dst, shape };
        let src_view = TensorView { data: src, shape };
        self.tensor.add_in_place(&mut dst_view, &src_view)
    }

    pub fn tensor_relu(&self, shape: [usize; 5], data: &'a mut [T]) {
        let mut view = TensorView { data, shape };
        self.tensor.relu(&mut view);
    }

    pub fn tensor_add_bias(&self, shape: [usize; 5], data: &'a mut [T], bias: &[T]) -> bool {
        let mut view = TensorView { data, shape };
        self.tensor.add_bias(&mut view, bias)
    }

    pub fn tensor_softmax(&self, shape: [usize; 5], data: &'a mut [T]) {
        let mut view = TensorView { data, shape };
        self.tensor.softmax_rows(&mut view);
    }

    pub fn tensor_get(
        &self,
        shape: [usize; 5],
        data: &'a mut [T],
        index: [usize; 5],
    ) -> Option<(usize, T)> {
        self.tensor.get_at(shape, data, index)
    }

    pub fn tensor_set(
        &self,
        shape: [usize; 5],
        data: &'a mut [T],
        index: [usize; 5],
        value: T,
    ) -> Option<usize> {
        self.tensor.set_at(shape, data, index, value)
    }

    pub fn tensor_ptrs(&self, shape: [usize; 5], data: &'a mut [T]) -> Option<(usize, usize)> {
        self.tensor.ptrs(shape, data)
    }

    pub fn tensor_matmul_add(
        &self,
        shape: [usize; 5],
        a: &'a mut [T],
        b: &'a mut [T],
        out: &'a mut [T],
        dims: [usize; 3],
    ) -> bool {
        let a_view = TensorView { data: a, shape };
        let b_view = TensorView { data: b, shape };
        let mut out_view = TensorView { data: out, shape };
        self.tensor
            .matmul_add(&a_view, &b_view, &mut out_view, dims[0], dims[1], dims[2])
    }

    pub fn matmul(&self, a: &[T], b: &[T], c: &mut [T], m: usize, k: usize, n: usize) -> bool {
        self.tensor.matmul_2d(a, b, c, m, k, n)
    }

    pub fn transpose(&self, a: &[T], out: &mut [T], m: usize, n: usize) -> bool {
        self.tensor.transpose_2d(a, out, m, n)
    }

    pub fn trace(&self, a: &[T], n: usize) -> T {
        self.tensor.trace(a, n)
    }

    pub fn solve_lower(&self, l: &[T], b: &[T], x: &mut [T], n: usize) -> bool {
        self.tensor.solve_lower(l, b, x, n)
    }

    pub fn solve_upper(&self, u: &[T], b: &[T], x: &mut [T], n: usize) -> bool {
        self.tensor.solve_upper(u, b, x, n)
    }

    pub fn max_abs(&self, values: &[T]) -> T {
        self.tensor.max_abs(values)
    }

    pub fn is_negligible(&self, value: T, scale: T) -> bool {
        self.tensor.is_negligible(value, scale)
    }

    pub fn lu(&self, a: &[T], n: usize, l: &mut [T], u: &mut [T]) -> bool {
        self.tensor.lu(a, n, l, u)
    }

    pub fn cholesky(&self, a: &[T], n: usize, l: &mut [T]) -> bool {
        self.tensor.cholesky(a, n, l)
    }

    pub fn qr(
        &self,
        a: &[T],
        m: usize,
        n: usize,
        q: &mut [T],
        r: &mut [T],
        scratch: &mut [T],
    ) -> bool {
        self.tensor.qr(a, m, n, q, r, scratch)
    }

    pub fn determinant(&self, a: &[T], n: usize, scratch: &mut [T]) -> Option<T> {
        self.tensor.determinant(a, n, scratch)
    }

    pub fn inverse(&self, a: &[T], n: usize, out: &mut [T], scratch: &mut [T]) -> bool {
        self.tensor.inverse(a, n, out, scratch)
    }

    pub fn eigenvalues(
        &self,
        a: &[T],
        n: usize,
        max_iter: usize,
        tol: T,
        out: &mut [T],
        scratch: &mut [T],
    ) -> bool {
        self.tensor
            .eigenvalues_qr(a, n, max_iter, tol, out, scratch)
    }

    pub fn eigenvectors(
        &self,
        a: &[T],
        dims: [usize; 2],
        tol: T,
        eigenvals: &mut [T],
        eigenvecs: &mut [T],
        scratch: &mut [T],
    ) -> bool {
        self.tensor
            .eigenvectors_qr(a, dims, tol, eigenvals, eigenvecs, scratch)
    }

    pub fn dense_fill(
        &self,
        shape: [usize; 5],
        data: &'a mut [T],
        value: T,
    ) -> Option<([usize; 5], usize)> {
        self.tensor.dense_fill(shape, data, value)
    }

    pub fn shared_size(&self, shape: [usize; 5], data: &[T]) -> Option<([usize; 5], usize)> {
        self.tensor.shared_size(shape, data)
    }

    pub fn static_zeroed<const N: usize>(&self, shape: [usize; 5]) -> Option<([usize; 5], usize)> {
        self.tensor.static_zeroed::<N>(shape)
    }

    pub fn ro_checksum(&self, shape: [usize; 5], data: &[T]) -> Option<(usize, u64)> {
        self.tensor.ro_checksum(shape, data)
    }

    pub fn view_mut_fill(&self, shape: [usize; 5], data: &'a mut [T], value: T) -> Option<usize> {
        self.tensor.view_mut_fill(shape, data, value)
    }

    pub fn view_mut_axpy(
        &self,
        shape: [usize; 5],
        data: &'a mut [T],
        offset: usize,
        alpha: T,
        src: &[T],
    ) -> Option<usize> {
        self.tensor.view_mut_axpy(shape, data, offset, alpha, src)
    }

    pub fn sgd_step(
        &self,
        shape: [usize; 5],
        data: &'a mut [T],
        grad: &'a mut [T],
        delta: &[T],
        lr: T,
    ) -> Option<([usize; 5], usize)> {
        self.tensor.sgd_step(shape, data, grad, delta, lr)
    }

    pub fn cache_push(
        &self,
        data: &'a mut [T],
        capacity: usize,
        num_heads: usize,
        head_dim: usize,
        tokens: &[T],
        out: &mut [T],
    ) -> Option<(usize, bool, usize)> {
        self.tensor
            .cache_push(data, capacity, num_heads, head_dim, tokens, out)
    }

    /// # Safety
    /// `ptr`, if non-null and the dimensions are nonzero and representable,
    /// must be properly aligned and valid for `capacity * num_heads * head_dim`
    /// initialized `T` elements in one allocation. The total byte size must not
    /// exceed `isize::MAX`; the memory must be exclusively accessible for the call.
    pub unsafe fn cache_from_raw(
        &self,
        ptr: *mut T,
        capacity: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Option<usize> {
        unsafe {
            self.tensor
                .cache_from_raw(ptr, capacity, num_heads, head_dim)
        }
    }

    pub fn gpu_probe(
        &self,
        ptr: *mut u8,
        byte_len: usize,
        shape: [usize; 5],
    ) -> Option<(usize, usize, [usize; 5])> {
        self.tensor.gpu_probe(ptr, byte_len, shape)
    }

    /// # Safety
    /// The first three tuple entries must point to properly aligned, initialized
    /// arrays containing at least `csr.3` row indices, column indices, and values,
    /// respectively, in valid allocations for the entire call. These arrays must
    /// not be mutated while read or overlap the mutable output slice.
    pub unsafe fn sparse_spmv(
        &self,
        csr: (*const usize, *const usize, *const T, usize),
        dims: [usize; 2],
        x: &[T],
        y: &mut [T],
    ) -> Option<([usize; 2], usize)> {
        unsafe { self.tensor.sparse_spmv(csr, dims, x, y) }
    }

    /// # Safety
    /// The first three tuple entries must point to properly aligned, initialized
    /// arrays containing at least `csr.3` row indices, column indices, and values,
    /// respectively, in valid allocations for the entire call. These arrays must
    /// not be mutated while read or overlap the mutable output slice.
    pub unsafe fn sparse_mask(
        &self,
        csr: (*const usize, *const usize, *const T, usize),
        dims: [usize; 2],
        scores: &mut [T],
    ) -> Option<usize> {
        unsafe { self.tensor.sparse_mask(csr, dims, scores) }
    }

    pub fn lazy_evaluate(
        &self,
        eval_fn: fn(*const u8, &mut [T]),
        opaque: *const u8,
        shape: [usize; 5],
        out: &mut [T],
    ) -> usize {
        self.tensor.lazy_evaluate(eval_fn, opaque, shape, out)
    }

    pub fn packed_dequant_row(
        &self,
        q: &[i8],
        shape: [usize; 5],
        row: usize,
        scale: T,
        out: &mut [T],
    ) -> Option<([usize; 5], usize)> {
        self.tensor.packed_dequant_row(q, shape, row, scale, out)
    }

    pub fn quantized_dequant(
        &self,
        q: &[i8],
        scales: &[T],
        group_size: usize,
        shape: [usize; 5],
        out: &mut [T],
    ) -> Option<([usize; 5], usize, usize)> {
        self.tensor
            .quantized_dequant(q, scales, group_size, shape, out)
    }

    pub fn emit(
        &self,
        payload: Buf<'a, T>,
        timestamp: Tick,
        origin: NodeId,
        mode: Mode,
    ) -> Result<Signal<'a, T>, PropagationError> {
        Signal::emitted(payload, timestamp, origin, mode)
    }

    pub fn signal_width(&self, signal: &Signal<'_, T>) -> usize {
        signal.width()
    }

    pub fn signal_meta(&self, signal: &Signal<'_, T>) -> Meta {
        signal.metadata()
    }

    pub fn modes(&self) -> [Mode; 4] {
        Mode::ALL
    }

    pub fn mode_code(&self, mode: Mode) -> u8 {
        mode.as_u8()
    }

    pub fn mode_from_code(&self, code: u8) -> Option<Mode> {
        Mode::from_u8(code)
    }

    pub fn advance_tick(&self, tick: Tick, delay: u32) -> Tick {
        tick.advance(delay)
    }

    pub fn node_id(&self, raw: u32) -> NodeId {
        NodeId(raw)
    }

    pub fn tick(&self, raw: u64) -> Tick {
        Tick(raw)
    }

    pub fn neutral_meta(&self) -> Meta {
        Meta::NEUTRAL
    }

    pub fn edge(&self, from: NodeId, to: NodeId) -> EdgeData {
        EdgeData::new(from, to)
    }

    pub fn weighted_edge(
        &self,
        from: NodeId,
        to: NodeId,
        w_offset: usize,
        w_len: usize,
    ) -> EdgeData {
        EdgeData::with_weights(from, to, w_offset, w_len)
    }

    pub fn routed_edge(
        &self,
        from: NodeId,
        to: NodeId,
        w_offset: usize,
        w_len: usize,
        metadata: Meta,
    ) -> EdgeData {
        EdgeData::with_route(from, to, w_offset, w_len, metadata)
    }

    pub fn law(&self, signal: &Signal<'_, T>) -> (u32, f32, f32, bool) {
        transport_law(signal)
    }

    pub fn deliver(&self, edge: &EdgeData, signal: &Signal<'_, T>) -> Delivery {
        edge.transport(signal)
    }

    pub fn route<E: Edge<T>>(&self, edge: &E, signal: &Signal<'_, T>) -> Delivery {
        edge.transport(signal)
    }

    pub fn edge_weights<'b>(&self, edge: &EdgeData, buffer: &'b Buf<'_, T>) -> Option<&'b [T]> {
        edge.weights(buffer)
    }

    pub fn wave_speed(&self) -> u32 {
        WAVE_SPEED
    }

    pub fn event_threshold(&self) -> f32 {
        EVENT_THRESHOLD
    }

    pub fn no_memory(&self) -> NodeMemory {
        NodeMemory::NONE
    }

    pub fn node_memory_total(&self, memory: &NodeMemory) -> usize {
        memory.total()
    }

    pub fn split_node_memory<'m>(
        &self,
        memory: &NodeMemory,
        buffer: &'m mut Buf<'_, T>,
    ) -> Option<(&'m mut [T], &'m mut [T], &'m mut [T])> {
        memory.split(buffer)
    }

    pub fn update_node<'s, N: Node<T>>(
        &self,
        node: &mut N,
        inbox: &'s [Signal<'s, T>],
    ) -> Result<Signal<'s, T>, NodeError> {
        node.update(inbox)
    }

    pub fn learn_node<N: Node<T>>(
        &self,
        node: &mut N,
        gradient: &[Signal<'_, T>],
    ) -> Result<(), NodeError> {
        node.learn(gradient)
    }

    pub fn synchronize_node<N: Node<T>>(&self, node: &mut N, tick: Tick) {
        node.synchronize(tick)
    }

    pub fn make_signal(
        &self,
        payload: Buf<'a, T>,
        timestamp: Tick,
        origin: NodeId,
        mode: Mode,
        confidence: f32,
        metadata: Meta,
    ) -> Result<Signal<'a, T>, PropagationError> {
        crate::propagation::make_signal(payload, timestamp, origin, mode, confidence, metadata)
    }

    pub fn validate_signal(&self, signal: &Signal<'_, T>) -> Result<(), PropagationError> {
        crate::propagation::validate_signal(signal)
    }

    pub fn make_signals<'s>(
        &self,
        signals: &'s [Signal<'s, T>],
    ) -> Result<Signals<'s, T>, PropagationError> {
        crate::propagation::make_signals(signals)
    }

    pub fn as_signals<'s>(&self, signals: &'s Signals<'s, T>) -> &'s [Signal<'s, T>] {
        crate::propagation::as_signals(signals)
    }

    pub fn reinterpret_signals(
        &self,
        signals: &mut [Signal<'_, T>],
        mode: Mode,
    ) -> Result<usize, PropagationError> {
        crate::propagation::reinterpret_signals(signals, mode)
    }

    pub fn signal_count(&self, signals: &Signals<'_, T>) -> usize {
        signals.len()
    }

    pub fn signals_empty(&self, signals: &Signals<'_, T>) -> bool {
        signals.is_empty()
    }

    pub fn aggregate_inbox(
        &self,
        signals: &[Signal<'_, T>],
        weights: &[T],
        decays: &[T],
        deliver: &[bool],
        out: &mut Buf<'_, T>,
    ) -> Result<usize, RoutingError> {
        crate::routing::aggregate_inbox(signals, weights, decays, deliver, out)
    }
}
