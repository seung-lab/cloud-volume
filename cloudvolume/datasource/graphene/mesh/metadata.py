from ...precomputed.mesh import PrecomputedMeshMetadata

import re

from cloudfiles import CloudFile

class GrapheneMeshMetadata(PrecomputedMeshMetadata):
  def sharding(self, layer_id):
    return self.info['sharding'][str(layer_id)]

  def fetch_info(self):
    if "initial_mesh_path" in self.meta.info.get("mesh_metadata", {}):
      mesh_path = self.meta.info["mesh_metadata"]["initial_mesh_path"]
      mesh_path = re.sub(r"/initial$", "", mesh_path)

      # Note: This is skipping caching, which is not great. We are
      # also guessing at the correct mesh path.
      info = CloudFile(self.meta.join(mesh_path, 'info')).get_json()
      if not info:
        return self.default_info()
      return info

    return super().fetch_info()

  @property
  def initial_mesh_cloudpath(self):
    mesh_meta = self.meta.info.get("mesh_metadata", {})
    return mesh_meta.get(
      "initial_mesh_path", 
      self.meta.join(self.cloudpath, self.mesh_path, self.sharded_mesh_dir)
    )

  @property
  def dynamic_mesh_cloudpath(self):
    mesh_meta = self.meta.info.get("mesh_metadata", {})
    return mesh_meta.get(
      "dynamic_mesh_path", 
      self.meta.join(self.cloudpath, self.mesh_path, self.unsharded_mesh_dir)
    )

  @property
  def sharded_mesh_dir(self):
    return "initial"
  
  @property
  def unsharded_mesh_dir(self):
    return self.meta.unsharded_mesh_dir
