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
    docs = [nodejs_22];
  };

  # LD_LIBRARY_PATH entries per integration
  integrationLibPaths = with pkgs; {
    duckdb = [stdenv.cc.cc.lib duckdb.lib];
    clickhouse = [clickhouse];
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
    version = "1.0.0-beta.31";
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
          linux_amd64 = "c5befd46d137224dead9419c346927026d5dceb7707e7a5f26d867432015d2d0";
          linux_arm64 = "f4ab111e9e0715068c64a8754fd83829d7d5c28d47c20a0e7e254608cb985ba8";
          darwin_amd64 = "25e54053a909ca2d13756c34094bf7f9b9e8fd64d8fe8fbac7e14e46c7579a08";
          darwin_arm64 = "36bca560333ba784964800556ed957b7b1027fd77460674d6f8528a4e682963b";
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
