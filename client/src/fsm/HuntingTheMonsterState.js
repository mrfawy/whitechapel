const HuntingTheMonsterState = function () {
  this.name = "Hunting the Monster";

  this.onCrossClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("move/police", node.id);
  };
};
export default HuntingTheMonsterState;
