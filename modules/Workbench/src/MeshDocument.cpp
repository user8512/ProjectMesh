#include "MeshDocument.h"

#include <utility>

namespace meshblock::workbench {

MeshDocument::MeshDocument(Mesh mesh, std::string path, uint32_t subdivisionLevel)
    : currentState(std::make_shared<MeshDocumentState>(
          MeshDocumentState{std::move(mesh), std::move(path), subdivisionLevel})) {}

void MeshDocument::replaceCurrent(MeshDocumentState nextState, std::string undoLabel) {
    auto replacement = std::make_shared<MeshDocumentState>(std::move(nextState));
    undoState = std::move(currentState);
    lastUndoLabel = std::move(undoLabel);
    currentState = std::move(replacement);
    ++changeCount;
}

bool MeshDocument::undo() {
    if (!undoState) {
        return false;
    }

    currentState = std::move(undoState);
    ++changeCount;
    clearUndo();
    return true;
}

void MeshDocument::clearUndo() {
    if (undoState) ++changeCount;
    undoState.reset();
    lastUndoLabel.clear();
}

} // namespace meshblock::workbench
