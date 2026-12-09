{
  lib,
  rustPlatform,
  pkg-config,
  cmake,
  shaderc,
  llvmPackages,
  makeWrapper,
  makeFontsConf,
  wayland,
  libxkbcommon,
  vulkan-headers,
  spirv-headers,
  vulkan-loader,
  libGL,
  libx11,
  libxcursor,
  libxi,
  libxrandr,
  fontconfig,
  dejavu_fonts,
}:

let
  runtimeLibs = [
    vulkan-loader
    libGL
    wayland
    libxkbcommon
    libx11
    libxcursor
    libxi
    libxrandr
  ];
in
rustPlatform.buildRustPackage {
  pname = "keyb";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../crates
    ];
  };

  cargoLock = {
    lockFile = ../Cargo.lock;
    # Both Rust crates are from the same Git tree, including its llama.cpp submodule.
    outputHashes."llama-cpp-2-0.1.162" = "sha256-jWkSRHcH7Yc21bYKrfh11N8IMtFDZ5P8xi0riujmXLc=";
  };

  nativeBuildInputs = [
    pkg-config
    cmake
    shaderc
    llvmPackages.clang
    rustPlatform.bindgenHook
    makeWrapper
  ];

  buildInputs = runtimeLibs ++ [
    fontconfig
    vulkan-headers
    spirv-headers
  ];

  env.LIBCLANG_PATH = "${lib.getLib llvmPackages.libclang}/lib";

  # cmake is only for llama-cpp-sys-2's build.rs, not a CMake project.
  dontUseCmakeConfigure = true;

  postInstall = ''
    install -Dm644 ${./keyb.desktop} $out/share/applications/keyb.desktop
    wrapProgram $out/bin/keyb \
      --prefix PATH : ${lib.makeBinPath [ fontconfig ]} \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runtimeLibs} \
      --set-default FONTCONFIG_FILE ${makeFontsConf { fontDirectories = [ dejavu_fonts ]; }}
  '';

  meta = {
    description = "Mouse-driven zooming on-screen keyboard";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = lib.platforms.linux;
    mainProgram = "keyb";
  };
}
