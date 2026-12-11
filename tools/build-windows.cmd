@echo off
rem Build the patched llama.cpp OpenCL backend on Windows (MSVC x64 + Ninja).
rem
rem   tools\build-windows.cmd <llama.cpp source dir> <build dir> <opencl sdk dir> [targets...]
rem
rem <opencl sdk dir> holds Khronos OpenCL-Headers and OpenCL-ICD-Loader checkouts
rem (fetched by tools\fetch-opencl-sdk.sh); the ICD loader is built and installed to
rem <opencl sdk dir>\install on first use. Default target: ggml-opencl.
rem Run CPU-heavy builds through the shared heavy slot on the workstation.

setlocal enabledelayedexpansion
set SRC=%~1
set BUILD=%~2
set SDK=%~3
if "%SRC%"=="" goto usage
if "%BUILD%"=="" goto usage
if "%SDK%"=="" goto usage
shift & shift & shift
set TARGETS=
:targets
if "%~1"=="" goto targets_done
set TARGETS=!TARGETS! %~1
shift
goto targets
:targets_done
if "%TARGETS%"=="" set TARGETS=ggml-opencl

set VCVARS=
for %%V in (
  "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) do if not defined VCVARS if exist %%V set VCVARS=%%~V
if not defined VCVARS (echo no vcvars64.bat found & exit /b 2)
echo [build] using %VCVARS%
call "%VCVARS%" >nul || exit /b 2

set INSTALL=%SDK%\install
if not exist "%INSTALL%\lib\OpenCL.lib" (
  echo [build] building the OpenCL ICD loader into %INSTALL%
  cmake -S "%SDK%\OpenCL-Headers" -B "%SDK%\build-headers" -G Ninja -DCMAKE_INSTALL_PREFIX="%INSTALL%" -DBUILD_TESTING=OFF || exit /b 3
  cmake --build "%SDK%\build-headers" --target install || exit /b 3
  cmake -S "%SDK%\OpenCL-ICD-Loader" -B "%SDK%\build-loader" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="%INSTALL%" -DCMAKE_INSTALL_PREFIX="%INSTALL%" -DBUILD_TESTING=OFF -DOPENCL_ICD_LOADER_HEADERS_DIR="%INSTALL%\include" || exit /b 3
  cmake --build "%SDK%\build-loader" --target install || exit /b 3
)

rem OpenCL API level the host code targets. 210 for AMD's GCN runtime: the platform is
rem OpenCL 2.1, and Windows ICD loaders as old as 2.2.6 do not export 3.0 entry points
rem (a 300 build dies at load with 0xC0000139 on clCreateBufferWithProperties).
if not defined OCL_TARGET set OCL_TARGET=210

cmake -S "%SRC%" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_PREFIX_PATH="%INSTALL%" ^
  -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_EMBED_KERNELS=ON ^
  -DGGML_OPENCL_TARGET_VERSION=%OCL_TARGET% ^
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF %EXTRA_CMAKE% || exit /b 4
rem EXTRA_CMAKE: extra -D options, e.g. set EXTRA_CMAKE=-DGGML_OPENCL_PROFILING=ON
rem (per-kernel timings in cl_profiling.csv; use a separate build dir).
cmake --build "%BUILD%" --target %TARGETS% || exit /b 5
echo [build] done: %TARGETS%
exit /b 0

:usage
echo usage: build-windows.cmd ^<llama.cpp dir^> ^<build dir^> ^<opencl sdk dir^> [targets...]
exit /b 1
