const StartMoveState = function () {
  this.name = "StartMoveState";
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("btn-move")) {
      getState().game.socket.emit("start/move", payload.id);
    }
  };
};
export default StartMoveState;
