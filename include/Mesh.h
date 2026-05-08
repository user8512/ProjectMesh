#pragma once

#include "MeshBlock.h"
#include "clustering.h"

#include <string>
#include <vector>

namespace meshblock {

class Mesh {
public:
    Mesh() = default;
    explicit Mesh(const std::string& meshFileName, const ClusteringParams& params = {});

    void loadMeshFile(const std::string& meshFileName, const ClusteringParams& params = {});
    void saveBlocks(const std::string& outputDirectory,
                    const std::string& prefix = "block") const;
    void clear();
    void printSummary() const;

    const MeshBlock& sourceBlock() const { return source; }
    const std::vector<MeshBlock>& meshBlocks() const { return blocks; }

private:
    MeshBlock source;
    std::vector<MeshBlock> blocks;
};

} // namespace meshblock
