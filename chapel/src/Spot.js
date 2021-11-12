import React, { useState } from "react";
import { scaleSequential } from "d3-scale";
import { useSelector, useDispatch } from "react-redux";
import { interpolateViridis, interpolateYlOrRd } from "d3-scale-chromatic";

const calcCandidateFill = (nodeId, candidate, currentFill) => {
  if (candidate && candidate.critical && candidate.critical.length > 0) {
    const max = candidate.critical[0].score;
    const min = candidate.critical[candidate.critical.length - 1].score;
    const candidatePathColor = scaleSequential()
      .domain([min, max])
      .interpolator(interpolateYlOrRd);
    const spotScore = candidate.critical.find((cr) => cr.node == nodeId);
    if (spotScore) {
      return candidatePathColor(+spotScore.score);
    } else {
      return currentFill;
    }
  }
};
function Spot({
  node,
  width,
  isClue = false,
  isKill = false,
  disabled = false,
}) {
  const [highlighted, setHighlighted] = useState(false);

  const candidate = useSelector((state) => state.candidate.data);
  const fill = calcCandidateFill(node.id, candidate, "#808080");

  const onMouseEnter = (ev) => {
    setHighlighted(true);
  };
  const onMouseLeave = (ev) => {
    setHighlighted(false);
  };
  const onClick = (ev) => {
    if (!disabled) {
      alert(JSON.stringify(node));
    }
  };
  return (
    <g
      className={[
        "spot",
        highlighted ? "highlighted" : "",
        isClue ? "clue" : "",
        isKill ? "kill" : "",
        node.disaled || disabled ? "disabled" : "",
      ].join(" ")}
      transform={`translate(${node.x},${node.y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <circle cx={width / 2} cy={width / 2} r={width / 2} fill={fill} />
      <text
        x={width / 2}
        y={width / 2}
        dominantBaseline="middle"
        textAnchor="middle"
      >
        {node.label}
      </text>
    </g>
  );
}

export default Spot;
