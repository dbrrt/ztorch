const std = @import("std");

pub const MAX_DIMS: usize = 8;

/// Zero-heap inline N-dimensional shape and stride metadata.
pub const Shape = struct {
    dims: [MAX_DIMS]usize = [_]usize{0} ** MAX_DIMS,
    strides: [MAX_DIMS]usize = [_]usize{0} ** MAX_DIMS,
    ndim: usize = 0,

    pub fn init(dims_in: []const usize) !Shape {
        if (dims_in.len > MAX_DIMS) return error.ExceedsMaxDims;
        var s = Shape{ .ndim = dims_in.len };
        if (dims_in.len == 0) return s;

        @memcpy(s.dims[0..dims_in.len], dims_in);
        var running_stride: usize = 1;
        var i: usize = dims_in.len;
        while (i > 0) {
            i -= 1;
            s.strides[i] = running_stride;
            running_stride *= if (dims_in[i] == 0) 1 else dims_in[i];
        }
        return s;
    }

    pub fn initWithStrides(dims_in: []const usize, strides_in: []const usize) !Shape {
        if (dims_in.len > MAX_DIMS or dims_in.len != strides_in.len) return error.InvalidShapeOrStrides;
        var s = Shape{ .ndim = dims_in.len };
        @memcpy(s.dims[0..dims_in.len], dims_in);
        @memcpy(s.strides[0..strides_in.len], strides_in);
        return s;
    }

    pub fn slice(self: *const Shape) []const usize {
        return self.dims[0..self.ndim];
    }

    pub fn strideSlice(self: *const Shape) []const usize {
        return self.strides[0..self.ndim];
    }

    pub fn numel(self: *const Shape) usize {
        if (self.ndim == 0) return 1;
        var total: usize = 1;
        for (self.dims[0..self.ndim]) |d| {
            total *= d;
        }
        return total;
    }

    pub fn isContiguous(self: *const Shape) bool {
        if (self.ndim == 0) return true;
        var expected: usize = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            const d = self.dims[i];
            if (d == 0) return true;
            if (d != 1 and self.strides[i] != expected) return false;
            expected *= d;
        }
        return true;
    }

    pub fn eqlDims(self: *const Shape, other: *const Shape) bool {
        if (self.ndim != other.ndim) return false;
        return std.mem.eql(usize, self.slice(), other.slice());
    }

    pub fn coordsToOffset(self: *const Shape, coords: []const usize) !usize {
        if (coords.len != self.ndim) return error.DimensionMismatch;
        var off: usize = 0;
        for (coords, 0..) |c, i| {
            if (c >= self.dims[i]) return error.IndexOutOfBounds;
            off += c * self.strides[i];
        }
        return off;
    }

    /// Maps a logical row-major index `0..numel()` to physical element offset
    /// taking arbitrary strides (including 0-stride broadcasted axes) into account.
    pub fn linearToOffset(self: *const Shape, linear_idx: usize) usize {
        if (self.ndim == 0) return 0;
        var rem = linear_idx;
        var offset: usize = 0;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            const d = self.dims[i];
            const coord = rem % d;
            rem /= d;
            offset += coord * self.strides[i];
        }
        return offset;
    }

    /// NumPy / PyTorch right-aligned broadcast output shape.
    pub fn broadcastShapes(a: *const Shape, b: *const Shape) !Shape {
        const out_ndim = @max(a.ndim, b.ndim);
        if (out_ndim > MAX_DIMS) return error.ExceedsMaxDims;
        var out_dims: [MAX_DIMS]usize = [_]usize{0} ** MAX_DIMS;

        var i: usize = 0;
        while (i < out_ndim) : (i += 1) {
            const out_axis = out_ndim - 1 - i;
            const da = if (i < a.ndim) a.dims[a.ndim - 1 - i] else 1;
            const db = if (i < b.ndim) b.dims[b.ndim - 1 - i] else 1;
            if (da != db and da != 1 and db != 1) {
                return error.IncompatibleBroadcastShapes;
            }
            out_dims[out_axis] = @max(da, db);
        }
        return Shape.init(out_dims[0..out_ndim]);
    }

    /// Expands `src` into `target_dims` using 0-strides for broadcasted axes.
    pub fn broadcastTo(src: *const Shape, target_dims: []const usize) !Shape {
        if (target_dims.len < src.ndim or target_dims.len > MAX_DIMS) {
            return error.IncompatibleBroadcastShapes;
        }
        var out = Shape{ .ndim = target_dims.len };
        @memcpy(out.dims[0..target_dims.len], target_dims);

        const pad = target_dims.len - src.ndim;
        for (0..target_dims.len) |axis| {
            if (axis < pad) {
                out.strides[axis] = 0;
            } else {
                const src_axis = axis - pad;
                const sd = src.dims[src_axis];
                const td = target_dims[axis];
                if (sd == td) {
                    out.strides[axis] = src.strides[src_axis];
                } else if (sd == 1) {
                    out.strides[axis] = 0;
                } else {
                    return error.IncompatibleBroadcastShapes;
                }
            }
        }
        return out;
    }
};

test "shape strides, contiguity, and broadcasting" {
    const a = try Shape.init(&.{ 2, 1, 4 });
    const b = try Shape.init(&.{ 3, 4 });
    try std.testing.expect(a.isContiguous());
    try std.testing.expectEqual(@as(usize, 8), a.numel());

    const out = try Shape.broadcastShapes(&a, &b);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3, 4 }, out.slice());

    const a_bcast = try a.broadcastTo(out.slice());
    try std.testing.expectEqualSlices(usize, &.{ 4, 0, 1 }, a_bcast.strideSlice());
    try std.testing.expect(!a_bcast.isContiguous());
    try std.testing.expectEqual(@as(usize, 5), a_bcast.linearToOffset(13)); // [1, 0, 1] -> 1*4 + 0 + 1

    const bad = try Shape.init(&.{ 2, 5 });
    try std.testing.expectError(error.IncompatibleBroadcastShapes, Shape.broadcastShapes(&a, &bad));
}
