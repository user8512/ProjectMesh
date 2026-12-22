#pragma once

#include "Mesh.h"

#include <cstdint>
#include <memory>
#include <string>

namespace meshblock::workbench {

struct MeshDocumentState {
    Mesh mesh;
    std::string path;
    uint32_t subdivisionLevel = 0;
};

class MeshDocument {
public:
    MeshDocument() = default;
    MeshDocument(Mesh mesh, std::string path, uint32_t subdivisionLevel = 0);

    const MeshDocumentState& state() const { return *currentState; }

    const Mesh& mesh() const { return currentState->mesh; }
    // Geometry is immutable while shared. Scheduling settings don't change the arrays.
    void setClusteringParams(const ClusteringParams& params) { currentState->mesh.setClusteringParams(params); }
    uint64_t revision() const { return changeCount; }

    const std::string& path() const { return currentState->path; }
    uint32_t subdivisionLevel() const { return currentState->subdivisionLevel; }

    bool canUndo() const { return undoState != nullptr; }
    const MeshDocumentState* previousState() const { return undoState.get(); }
    // Retain geometry across replacement and undo without copying its arrays.
    using Snapshot = std::shared_ptr<const MeshDocumentState>;
    Snapshot snapshot() const { return currentState; }
    Snapshot previousSnapshot() const { return undoState; }
    const std::string& undoLabel() const { return lastUndoLabel; }

    void replaceCurrent(MeshDocumentState nextState, std::string undoLabel);
    bool undo();
    void clearUndo();

private:
    uint64_t changeCount = 0;
    std::shared_ptr<MeshDocumentState> currentState = std::make_shared<MeshDocumentState>();
    std::shared_ptr<MeshDocumentState> undoState;
    std::string lastUndoLabel;
};

} // namespace meshblock::workbench
