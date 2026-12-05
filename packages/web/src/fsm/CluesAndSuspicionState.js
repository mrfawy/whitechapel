const CluesAndSuspicionState = function () {
  this.name = "Clues and Suspicion";

  this.onSpotClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("search", node.id);
  };

  this.onSpotClick_ctrl = (node, { dispatch, getState }) => {
    getState().game.socket.emit("arrest", node.id);
  };
};
export default CluesAndSuspicionState;
