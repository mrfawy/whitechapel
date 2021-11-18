import React, { useEffect } from "react";
import { scaleSequential } from "d3-scale";
import { useSelector, useDispatch } from "react-redux";
import { interpolateGreens } from "d3-scale-chromatic";
import Spot from "./Spot";
import { getDegree } from "./features/degreeSlice";

const calcColorRange = (degree) => {
  if (degree && degree.length > 0) {
    const max = degree[0].degree;
    const min = degree[degree.length - 1].degree;
    return scaleSequential().domain([min, max]).interpolator(interpolateGreens);
  }
};

function DegreeViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.degreeEnabled);
  const graph = useSelector((state) => state.board.graph);
  const degree = useSelector((state) => state.degree.data);
  const dispatch = useDispatch();
  useEffect(() => {
    dispatch(getDegree());
  }, []);

  const colorRange = calcColorRange(degree);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {!disabled &&
        degree &&
        degree.map((n) => {
          return (
            <Spot
              key={`degree-${n.node}`}
              node={idToNode(n.node)}
              width={spotWidth}
              className="degree"
              fill={colorRange(+n.degree)}
            />
          );
        })}
    </g>
  );
}

export default DegreeViewer;
