const HuntingTheMonsterState = function () {
  this.name = "Hunting the Monster";

  this.onCrossClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("move/police", node.id);
  };
  //if police resides in a spot, we can click it too
  this.onSpotClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("move/police", node.id);
  };
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    switch (id) {
      case "btn-night": {
        getState().game.socket.emit("night/advance");
        break;
      }
      case "btn-police": {
        getState().game.socket.emit("move/police/ai");
        break;
      }
      default:
        break;
    }
  };
};
export default HuntingTheMonsterState;
