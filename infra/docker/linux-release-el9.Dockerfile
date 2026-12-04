# Build environment for the Linux x86-64 release archive.
#
# Enterprise Linux 9 ships glibc 2.34 and GCC 11 (GLIBCXX_3.4.29). Building
# here sets the oldest glibc and libstdc++ a Linux download needs, so the same
# archive runs on RHEL 9 and on newer distributions such as Ubuntu 24.04.
ARG BASE_IMAGE=docker.io/library/almalinux:9.7
FROM ${BASE_IMAGE}

ARG RUST_TOOLCHAIN=1.90.0
RUN dnf -y install dnf-plugins-core epel-release \
 && dnf config-manager --set-enabled crb \
 && dnf -y install --setopt=install_weak_deps=False \
      binutils ca-certificates cmake diffutils file findutils gcc gcc-c++ git \
      hdf5-devel lapack-devel make openblas-devel openssl-devel perl-core \
      pkgconf-pkg-config python3 systemd-devel dbus-devel tar xz zeromq-devel \
      zlib-devel libX11-devel libxkbcommon-devel wayland-devel \
 && dnf clean all

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
          --component rustfmt,clippy --no-modify-path \
 && chmod -R a+rX /opt/rustup /opt/cargo \
 && rustc -V && ldd --version | head -n 1
