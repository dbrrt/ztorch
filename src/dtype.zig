const std = @import("std");

/// Brain Floating-Point 16-bit representation (1 sign, 8 exponent, 7 mantissa bits).
pub const BFloat16 = packed struct(u16) {
    bits: u16,

    pub fn fromF32(val: f32) BFloat16 {
        const u: u32 = @bitCast(val);
        // Propagate NaN payload instead of rounding into Inf.
        if ((u & 0x7F80_0000) == 0x7F80_0000 and (u & 0x007F_FFFF) != 0) {
            return .{ .bits = @truncate((u >> 16) | 0x0040) };
        }
        // Round to nearest even.
        const lsb: u32 = (u >> 16) & 1;
        const rounding_bias: u32 = 0x7FFF + lsb;
        return .{ .bits = @truncate((u +% rounding_bias) >> 16) };
    }

    pub fn toF32(self: BFloat16) f32 {
        const u: u32 = @as(u32, self.bits) << 16;
        return @bitCast(u);
    }
};

/// Element scalar data types supported by ztorch tensors.
pub const DType = enum(u8) {
    f16,
    bf16,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    u8,
    bool_type,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool_type, .i8, .u8 => 1,
            .f16, .bf16, .i16 => 2,
            .f32, .i32 => 4,
            .f64, .i64 => 8,
        };
    }

    pub fn isFloatingPoint(self: DType) bool {
        return switch (self) {
            .f16, .bf16, .f32, .f64 => true,
            else => false,
        };
    }

    pub fn isIntegral(self: DType) bool {
        return switch (self) {
            .i8, .i16, .i32, .i64, .u8 => true,
            else => false,
        };
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f16 => "float16",
            .bf16 => "bfloat16",
            .f32 => "float32",
            .f64 => "float64",
            .i8 => "int8",
            .i16 => "int16",
            .i32 => "int32",
            .i64 => "int64",
            .u8 => "uint8",
            .bool_type => "bool",
        };
    }

    pub fn safeTensorsName(self: DType) []const u8 {
        return switch (self) {
            .f16 => "F16",
            .bf16 => "BF16",
            .f32 => "F32",
            .f64 => "F64",
            .i8 => "I8",
            .i16 => "I16",
            .i32 => "I32",
            .i64 => "I64",
            .u8 => "U8",
            .bool_type => "BOOL",
        };
    }

    pub fn fromSafeTensorsName(tag: []const u8) ?DType {
        if (std.mem.eql(u8, tag, "F16")) return .f16;
        if (std.mem.eql(u8, tag, "BF16")) return .bf16;
        if (std.mem.eql(u8, tag, "F32")) return .f32;
        if (std.mem.eql(u8, tag, "F64")) return .f64;
        if (std.mem.eql(u8, tag, "I8")) return .i8;
        if (std.mem.eql(u8, tag, "I16")) return .i16;
        if (std.mem.eql(u8, tag, "I32")) return .i32;
        if (std.mem.eql(u8, tag, "I64")) return .i64;
        if (std.mem.eql(u8, tag, "U8")) return .u8;
        if (std.mem.eql(u8, tag, "BOOL")) return .bool_type;
        return null;
    }

    pub fn fromZigType(comptime T: type) DType {
        return switch (T) {
            f16 => .f16,
            BFloat16 => .bf16,
            f32 => .f32,
            f64 => .f64,
            i8 => .i8,
            i16 => .i16,
            i32 => .i32,
            i64 => .i64,
            u8 => .u8,
            bool => .bool_type,
            else => @compileError("Unsupported ztorch tensor element type: " ++ @typeName(T)),
        };
    }

    /// PyTorch-compatible scalar type promotion lattice.
    pub fn promote(a: DType, b: DType) DType {
        if (a == b) return a;
        if (a == .f64 or b == .f64) return .f64;
        if (a == .f32 or b == .f32) return .f32;
        if ((a == .f16 and b == .bf16) or (a == .bf16 and b == .f16)) return .f32;
        if (a == .bf16 or b == .bf16) return .bf16;
        if (a == .f16 or b == .f16) return .f16;
        if (a == .i64 or b == .i64) return .i64;
        if (a == .i32 or b == .i32) return .i32;
        if (a == .i16 or b == .i16) return .i16;
        if (a == .i8 and b == .u8) return .i16;
        if (a == .u8 and b == .i8) return .i16;
        if (a == .i8 or b == .i8) return .i8;
        if (a == .u8 or b == .u8) return .u8;
        return .bool_type;
    }
};

test "dtype sizes, promotion, and bfloat16 conversion" {
    try std.testing.expectEqual(@as(usize, 4), DType.f32.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.bf16.byteSize());
    try std.testing.expectEqual(DType.f32, DType.promote(.f16, .bf16));
    try std.testing.expectEqual(DType.f64, DType.promote(.f32, .f64));
    try std.testing.expectEqual(DType.i16, DType.promote(.i8, .u8));
    try std.testing.expectEqual(DType.f32, DType.fromSafeTensorsName("F32").?);

    const bf = BFloat16.fromF32(3.140625);
    try std.testing.expectApproxEqAbs(@as(f32, 3.140625), bf.toF32(), 1e-2);

    const nan_bf = BFloat16.fromF32(std.math.nan(f32));
    try std.testing.expect(std.math.isNan(nan_bf.toF32()));
}
