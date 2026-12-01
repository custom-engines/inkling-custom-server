# Security policy

## Supported versions

Only the latest tagged release receives security fixes.

## Reporting a vulnerability

Do not open a public issue. Use GitHub's private vulnerability reporting on the
repository page (Security → Report a vulnerability), or email the maintainer
listed in the org profile.

Include:

- affected version or commit;
- a minimal reproduction;
- impact, for example remote crash or file read.

You should get a response within 7 days. Please allow time for a fix before
public disclosure.

## Scope notes

This engine runs a local model with no authentication and binds to `127.0.0.1`
by default. If you bind it to a public interface, put it behind a reverse proxy
with authentication. The server has no sandbox: prompt content cannot read
files, but the process can, and any future tool use must be treated as untrusted
code execution.
