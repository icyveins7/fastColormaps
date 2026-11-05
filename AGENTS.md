# Code style

- Document all functions with Doxygen-style comments.
- Put Doxygen prose before parameter sections, with blank lines between the brief, template parameters, parameters, and return sections; do not separate entries within a section.
- Prefer unqualified `size_t`, `int32_t`, `uint32_t`, and similar types when available.
- Prefix template type parameters with `T` (for example, `Tpixel`); non-type parameters such as `LutSize` are exempt.
- Use two spaces per indentation level.
