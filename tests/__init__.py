import os
import tempfile

# Tests must not depend on the user's config.toml, downloaded data or cached previews
for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
    os.environ[variable] = tempfile.mkdtemp(prefix="astro-tests-")
