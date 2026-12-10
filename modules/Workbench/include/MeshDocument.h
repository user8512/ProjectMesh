#pragma once

#include "Mesh.h"

#include <cstdint>
#include <optional>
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

    const MeshDocumentState& state() const { return currentState; }
    MeshDocumentState& state() { return currentState; }

    const Mesh& mesh() const { return currentState.mesh; }
    Mesh& mesh() { return currentState.mesh; }

    const std::string& path() const { return currentState.path; }
    uint32_t subdivisionLevel() const { return currentState.subdivisionLevel; }

    bool canUndo() const { return undoState.has_value(); }
    const MeshDocumentState* previousState() const { return undoState ? &*undoState : nullptr; }
    const std::string& undoLabel() const { return lastUndoLabel; }

    void replaceCurrent(MeshDocumentState nextState, std::string undoLabel);
    bool undo();
    void clearUndo();

private:
    MeshDocumentState currentState;
    std::optional<MeshDocumentState> undoState;
    std::string lastUndoLabel;
};

} // namespace meshblock::workbench
