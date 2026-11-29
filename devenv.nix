{
  pkgs,
  lib,
  config,
  inputs,
  ...
}: let
  # Map DEVENV_PYTHON_VERSION to nixpkgs packages (all pre-built)
  pythonVersionEnv = builtins.getEnv "DEVENV_PYTHON_VERSION";
  pythonVersion =
    if pythonVersionEnv == ""
    then "3.11"
    else pythonVersionEnv;
  pythonPackages = {
    "3.11" = pkgs.python311;
    "3.12" = pkgs.python312;
    "3.13" = pkgs.python313;
    "3.14" = pkgs.python314;
  };
  selectedPython = pythonPackages.${pythonVersion} or (throw "Unsupported Python version: ${pythonVersion}");

  # Minimal packages needed by all shells
  corePackages = with pkgs; [
    stdenv.cc
    git
    uv
    just
  ];

  # System packages per integration (only those needing native deps)
  integrationPackages = with pkgs; {
    duckdb = [duckdb];
    clickhouse = [clickhouse];
    postgres = [postgresql];
    docs = [
      nodejs_22
      cairo
      pango
      gdk-pixbuf
      gobject-introspection
      freetype
      libffi
      libjpeg
      libpng
      zlib
      harfbuzz
      pngquant
    ];
  };

  # LD_LIBRARY_PATH entries per integration
  integrationLibPaths = with pkgs; {
    duckdb = [stdenv.cc.cc.lib duckdb.lib];
    clickhouse = [clickhouse];
    docs = [cairo pango gdk-pixbuf harfbuzz];
  };

  # Build LD_LIBRARY_PATH from a list of integration names
  makeLinuxLibPath = integrations:
    lib.optionalString pkgs.stdenv.isLinux (lib.makeLibraryPath (
      lib.concatMap (name: integrationLibPaths.${name} or []) integrations
    ));

  # All integration names
  allIntegrations = builtins.attrNames integrationPackages;

  # dagger/nix only packages stable releases; track the 1.0 betas until 1.0.0 lands there.
  dagger = inputs.dagger.packages.${pkgs.stdenv.hostPlatform.system}.dagger.overrideAttrs (_: let
    # make sure to run `dagger generate -y` after updating
    version = "1.0.0-beta.30";
    platform =
      {
        x86_64-linux = "linux_amd64";
        aarch64-linux = "linux_arm64";
        x86_64-darwin = "darwin_amd64";
        aarch64-darwin = "darwin_arm64";
      }.${
        pkgs.stdenv.hostPlatform.system
      };
  in {
    inherit version;
    src = pkgs.fetchurl {
      url = "https://dl.dagger.io/dagger/releases/${version}/dagger_v${version}_${platform}.tar.gz";
      sha256 =
        {
          linux_amd64 = "e3e2de23d5b83914ba059c248a497e6a50d82aa3b679aa0710e2969436a2d88f";
          linux_arm64 = "130ab71fdbd6dda95aa9d6615cab3f1342250a5af132fe5a049da1ef5b530e04";
          darwin_amd64 = "c916ebcc3a107ebd6e5f0ab04eba20b53617c0353d90ca7b65c67819c5fda3df";
          darwin_arm64 = "5f264e494ed8ce0fde40a5fff656f0d723e0c8d96adfb81b8862b8ce9f5ddee9";
        }.${
          platform
        };
    };
  });
in {
  # https://devenv.sh/languages/
  languages.python = {
    enable = true;
    package = selectedPython;
  };

  dotenv.enable = true;

  # Main shell: all system packages for local development
  packages =
    corePackages
    ++ [pkgs.graphviz pkgs.git-cliff dagger]
    ++ lib.concatMap (name: integrationPackages.${name}) allIntegrations;

  # Environment variables
  env = {
    UV_PYTHON_PREFERENCE = "only-system";
    UV_PREVIEW = "1";
    PG_BIN = "${pkgs.postgresql}/bin";

    # Silence the Material for MkDocs "MkDocs 2.0" upgrade notice.
    NO_MKDOCS_2_WARNING = "1";

    LD_LIBRARY_PATH = makeLinuxLibPath allIntegrations;

    DYLD_FALLBACK_LIBRARY_PATH = lib.optionalString pkgs.stdenv.isDarwin (lib.makeLibraryPath [
      pkgs.cairo
      pkgs.pango
      pkgs.gdk-pixbuf
      pkgs.gobject-introspection
      pkgs.freetype
      pkgs.libffi
      pkgs.libjpeg
      pkgs.libpng
      pkgs.zlib
      pkgs.harfbuzz
    ]);
  };

  enterShell = ''
    echo "🚀 Metaxy development environment"
    echo "Python: $(python --version)"
  '';

  enterTest = ''
    echo "Testing Python..."
    python --version

    echo "Testing DuckDB..."
    duckdb --version

    echo "Testing PostgreSQL binaries..."
    ${pkgs.postgresql}/bin/pg_ctl --version || { echo "ERROR: pg_ctl failed"; exit 1; }
    ${pkgs.postgresql}/bin/initdb --version || { echo "ERROR: initdb failed"; exit 1; }

    echo "All tools verified successfully!"
  '';
}
