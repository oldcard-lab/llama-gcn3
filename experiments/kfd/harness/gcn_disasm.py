"""Disassemble GCN words with the system libLLVM (the one Mesa loads); no LLVM tools needed.
Usage: python3 gcn_disasm.py gfx802 0xBE8200FF 0xC0DE5EED ...  (words in little-endian dword order)"""
import ctypes, ctypes.util, glob, struct, sys
lib = sorted(glob.glob('/usr/lib/x86_64-linux-gnu/libLLVM*.so*'))[-1]
L = ctypes.CDLL(lib)
for f in ('LLVMInitializeAMDGPUTargetInfo', 'LLVMInitializeAMDGPUTargetMC', 'LLVMInitializeAMDGPUDisassembler'):
    getattr(L, f)()
L.LLVMCreateDisasmCPU.restype = ctypes.c_void_p
L.LLVMCreateDisasmCPU.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
L.LLVMDisasmInstruction.restype = ctypes.c_size_t
L.LLVMDisasmInstruction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
dc = L.LLVMCreateDisasmCPU(b'amdgcn--', sys.argv[1].encode(), None, 0, None, None)
assert dc, 'no AMDGPU disassembler in ' + lib
code = b''.join(struct.pack('<I', int(w, 16)) for w in sys.argv[2:])
buf = ctypes.create_string_buffer(code)
out = ctypes.create_string_buffer(256)
pc = 0
print(lib)
while pc < len(code):
    n = L.LLVMDisasmInstruction(dc, ctypes.byref(buf, pc), len(code) - pc, pc, out, 256)
    if n == 0:
        print(f'{pc:4d}: <invalid>'); pc += 4; continue
    words = ' '.join(f'0x{w:08X}' for w in struct.unpack(f'<{n//4}I', code[pc:pc+n]))
    print(f'{pc:4d}: {words:24s} {out.value.decode().strip()}')
    pc += n
