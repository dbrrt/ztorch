const std = @import("std");

pub const DeviceKind = enum(u8) {
    cpu,
    cuda,
    mlx,

    pub fn name(self: DeviceKind) []const u8 {
        return switch (self) {
            .cpu => "cpu",
            .cuda => "cuda",
            .mlx => "mlx",
        };
    }
};

/// Compute target descriptor analogous to `torch.device`.
pub const Device = struct {
    kind: DeviceKind = .cpu,
    index: u16 = 0,

    pub fn cpu() Device {
        return .{ .kind = .cpu, .index = 0 };
    }

    pub fn cuda(index: u16) Device {
        return .{ .kind = .cuda, .index = index };
    }

    pub fn mlx(index: u16) Device {
        return .{ .kind = .mlx, .index = index };
    }

    pub fn eql(self: Device, other: Device) bool {
        return self.kind == other.kind and self.index == other.index;
    }

    pub fn parse(spec: []const u8) !Device {
        var it = std.mem.splitScalar(u8, spec, ':');
        const kind_str = it.first();
        const kind: DeviceKind = if (std.mem.eql(u8, kind_str, "cpu"))
            .cpu
        else if (std.mem.eql(u8, kind_str, "cuda"))
            .cuda
        else if (std.mem.eql(u8, kind_str, "mlx"))
            .mlx
        else
            return error.InvalidDeviceString;

        const idx: u16 = if (it.next()) |idx_str|
            try std.fmt.parseInt(u16, idx_str, 10)
        else
            0;

        if (it.next() != null) return error.InvalidDeviceString;
        return .{ .kind = kind, .index = idx };
    }

    pub fn formatBuf(self: Device, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}:{d}", .{ self.kind.name(), self.index });
    }
};

test "device creation, equality, and parsing" {
    const c = Device.cpu();
    const g0 = Device.cuda(0);
    const g1 = Device.cuda(1);
    const m0 = Device.mlx(0);

    try std.testing.expect(c.eql(try Device.parse("cpu")));
    try std.testing.expect(g0.eql(try Device.parse("cuda")));
    try std.testing.expect(g1.eql(try Device.parse("cuda:1")));
    try std.testing.expect(m0.eql(try Device.parse("mlx:0")));
    try std.testing.expect(!g0.eql(g1));
    try std.testing.expectError(error.InvalidDeviceString, Device.parse("rocm:99:1"));

    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("mlx:0", try m0.formatBuf(&buf));
}
