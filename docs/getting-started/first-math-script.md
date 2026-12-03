---
description: Write and run a first MATLAB-syntax script in RunMat from RunMat Desktop, the runmat command line or the agent.
keywords: [first script, hello world, .m file, MATLAB syntax, runmat command line, RunMat Desktop]
---
# First math script

Math in RunMat is written in MATLAB syntax, in `.m` files. This page runs a one-line script three ways.

## Write the script

Save a file named `hello.m` with this line:

```matlab
disp("Hello, World!");
```

## Run it

In RunMat Desktop, create `hello.m` in a project, paste the line, and select **Run**. The output appears in the Command Window. [Run code](/docs/desktop/run-code) describes the Run menu.

From the command line:

```bash
runmat hello.m
```

The script prints:

```text
Hello, World!
```

With the agent, ask it to run `hello.m`. It runs the same file and shows the same output.

## Read next

- [Projects and runmat.toml](/docs/get-started/projects): run several files as one project.
- [MATLAB compatibility](/docs/runtime/matlab-compatibility): what MATLAB code runs in RunMat.
- [Plotting](/docs/runtime/plotting): draw a first figure.
