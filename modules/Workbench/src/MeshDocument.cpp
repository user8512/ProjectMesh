#include "MeshDocument.h"

#include <utility>

namespace meshblock::workbench {

MeshDocument::MeshDocument(Mesh mesh, std::string path, uint32_t subdivisionLevel)
    : currentState{std::move(mesh), std::move(path), subdivisionLevel} {}

void MeshDocument::replaceCurrent(MeshDocumentState nextState, std::string undoLabel) {
    undoState = std::move(currentState);
    lastUndoLabel = std::move(undoLabel);
    currentState = std::move(nextState);
}

bool MeshDocument::undo() {
    if (!undoState) {
        return false;
    }

    currentState = std::move(*undoState);
    clearUndo();
    return true;
}

void MeshDocument::clearUndo() {
    undoState.reset();
    lastUndoLabel.clear();
}

} // namespace meshblock::workbench
