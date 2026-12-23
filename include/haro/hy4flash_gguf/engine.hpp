// Native engine entry point for the hy_v4_flash GGUF architecture.
#pragma once

namespace haro::hy4_flash {

/// The engine's command line (haro's own flag names where they mean the same thing). Returns the process exit
/// code. Build-guarded: `haro` only calls this when HARO_HAVE_HY4_FLASH is defined.
int run(int argc, char** argv);

}  // namespace haro::hy4_flash
