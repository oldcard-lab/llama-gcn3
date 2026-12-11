"""Print AMD device-attribute query values used by the host patch (vendor id, wavefront width)."""
import ctypes as C, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P
n = P.u32(); P.clGetPlatformIDs(0, None, C.byref(n)); plats = (P.vp * n.value)(); P.clGetPlatformIDs(n.value, plats, None)
for p in plats:
    pname = P.info_str(P.clGetPlatformInfo, p, P.CL_PLATFORM_NAME)
    nd = P.u32(); P.clGetDeviceIDs(p, P.CL_DEVICE_TYPE_GPU, 0, None, C.byref(nd))
    devs = (P.vp * nd.value)(); P.clGetDeviceIDs(p, P.CL_DEVICE_TYPE_GPU, nd.value, devs, None)
    for d in devs:
        print(pname, '|', P.info_str(P.clGetDeviceInfo, d, P.CL_DEVICE_NAME),
              '| vendor_id 0x%x' % (P.info_num(P.clGetDeviceInfo, d, 0x1001, P.u32) or 0),
              '| vendor', P.info_str(P.clGetDeviceInfo, d, 0x102C),
              '| wavefront(0x4043)', P.info_num(P.clGetDeviceInfo, d, 0x4043, P.u32),
              '| simd_width(0x4041)', P.info_num(P.clGetDeviceInfo, d, 0x4041, P.u32))
