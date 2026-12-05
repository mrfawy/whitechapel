import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";
import Edge from "./Edge";
import Cross from "./Cross";
import PathViewer from "./PathViewer";
import ClueViewer from "./ClueViewer";
import CandidateViewer from "./CandidateViewer";
import DegreeViewer from "./DegreeViewer";
import AlleyViewer from "./AlleyViewer";
import PoliceViewer from "./PoliceViewer";
import JackViewer from "./JackViewer";
import MincutViewer from "./MincutViewer";
import FutureViewer from "./FutureViewer";
import HideoutViewer from "./HideoutViewer";
const spotWidth = 30;
const crossWidth = 10;
function Graph({ disabled }) {
  const board = useSelector((state) => state.board.selectedGraph);
  if (!board) return "loading";
  else
    return (
      <g opacity={disabled ? "0" : "1"}>
        {board.links.map((e, i) => {
          return (
            <Edge
              key={`edge-${i}`}
              edge={{
                source: board.nodes.find((n) => n.id === e.source),
                target: board.nodes.find((n) => n.id === e.target),
                points: e.points,
                disabled: false,
              }}
              spotWidth={spotWidth}
              crossWidth={crossWidth}
            />
          );
        })}
        <PathViewer spotWidth={spotWidth} crossWidth={crossWidth} />
        {board.nodes.map((n) => {
          if (n.type === "spot") {
            return <Spot key={n.id} node={n} width={spotWidth} />;
          } else {
            return <Cross key={n.id} node={n} width={crossWidth} />;
          }
        })}
        <CandidateViewer spotWidth={spotWidth} />
        <FutureViewer spotWidth={spotWidth} />
        <MincutViewer spotWidth={spotWidth} />
        <PoliceViewer spotWidth={spotWidth} />
        <ClueViewer spotWidth={spotWidth} />
        <AlleyViewer spotWidth={spotWidth} />
        <DegreeViewer spotWidth={spotWidth} />
        <HideoutViewer spotWidth={spotWidth} />
        <JackViewer spotWidth={spotWidth} />
      </g>
    );
}
export default Graph;
