# patches/

Out-of-tree patches for the ATOM tree, if one is ever needed.

The project's rule is zero diff on the ATOM tree: everything belongs in
`compat/` or `adapter/`. A patch here is the escape hatch for a change that
genuinely cannot live outside the tree, and each one must state why in its
commit message.
