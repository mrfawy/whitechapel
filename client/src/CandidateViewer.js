import React, { useEffect } from "react";
import { scaleSequential } from "d3-scale";
import { useSelector, useDispatch } from "react-redux";
import { interpolateYlOrRd } from "d3-scale-chromatic";
import Spot from "./Spot";
import { getCandidate, setCandidate } from "./features/candidateSlice";

const calcColorRange = (candidate) => {
  if (candidate && candidate.critical && candidate.critical.length > 0) {
    const max = candidate.critical[0].score;
    const min = candidate.critical[candidate.critical.length - 1].score;
    return scaleSequential().domain([min, max]).interpolator(interpolateYlOrRd);
  }
};

function CandidateViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.candidateEnabled);
  const graph = useSelector((state) => state.board.graph);
  const gameState = useSelector((state) => state.game.gameState);
  const candidate = useSelector((state) => state.candidate.data);

  const dispatch = useDispatch();

  const socket = useSelector((state) => state.game.socket);
  useEffect(() => {
    socket.on("candidate", (gameState) => {
      dispatch(setCandidate(gameState));
    });

    socket.emit("candidate");
  }, [socket, gameState]);

  const colorRange = calcColorRange(candidate);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {candidate &&
        candidate.critical.map((n) => {
          return (
            <Spot
              key={`critical-${n.node}`}
              node={idToNode(n.node)}
              width={spotWidth}
              className="candidate"
              fill={colorRange(+n.score)}
            />
          );
        })}
    </g>
  );
}

export default CandidateViewer;
