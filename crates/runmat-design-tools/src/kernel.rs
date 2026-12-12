//! The kernel the design tools regenerate on. With the `occt` feature, [`install`] makes OCCT
//! the runtime's kernel (once per process), the same kernel Desktop and the browser run, so
//! `design.check`, `inspect`, `render` and `export` give Desktop's answers. Without it the
//! runtime keeps the grid test double (the tools' own tests).

/// Installs OCCT as the design kernel when the `occt` feature is on; otherwise does nothing.
/// Safe to call before every tool call. The first installation in a process wins.
///
/// The kernel reads a part's imports only from the files the host passed ([`with_imports`]),
/// never from disk: the servers run these tools on other people's designs, and a part that
/// imports `/etc/…` or `../../…` must not read the server's disk. Hosts gather the STEP files a
/// part imports ([`crate::dependencies`] lists them). A host that runs on its user's own files
/// calls [`install_local`] first instead.
pub fn install() {
    #[cfg(feature = "occt")]
    {
        runmat_cad_wasm::kernel::install("occt", || {
            Box::new(runmat_geometry_io::OcctKernel::imports_only())
        });
    }
}

/// [`install`] for a host that runs on its user's own files (the CLI, the editor's language
/// server): a part's imports that aren't among the files passed are read from the user's disk.
/// Servers never call this.
pub fn install_local() {
    #[cfg(feature = "occt")]
    {
        runmat_cad_wasm::kernel::install(
            "occt",
            || Box::new(runmat_geometry_io::OcctKernel::new()),
        );
    }
}

/// Runs `f` with the STEP files among `files` as the kernel's imports, so a part's
/// `import(source = …)` reads the file the host gathered. On the [`install`] kernel a source that
/// isn't among them fails and nothing is read from disk for it. Without the `occt` feature it
/// just runs `f`.
pub fn with_imports<T>(files: &crate::Files, f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "occt")]
    {
        runmat_geometry_io::with_step_imports(runmat_geometry_io::step_imports(files), f)
    }
    #[cfg(not(feature = "occt"))]
    {
        let _ = files;
        f()
    }
}

/// The name of the kernel the tools regenerate on (`occt`, or `reference` for the test double).
pub fn name() -> &'static str {
    install();
    runmat_cad_wasm::kernel::name()
}

pub use runmat_cad_wasm::kernel::DesignKernel;

/// A fresh kernel for one regeneration: OCCT with the `occt` feature, else the test double.
pub fn make() -> Box<dyn DesignKernel> {
    install();
    runmat_cad_wasm::kernel::make()
}
