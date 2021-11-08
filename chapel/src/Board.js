import React,{useReducer} from 'react'
import Spot from './Spot'
import Edge from './Edge'
const clickBobbie=(ev)=> 
   console.log(ev)

const spotWidth=50
const crossWidth=20
const nodes=[
    {id:'n1', label:'195', x:100 ,y:100 , type:'spot'},
    {id:'n2', label:'20', x:200 ,y:300, type:'spot'},
    {id:'n3', label:'84', x:300 ,y:400, type:'spot'},
]
const links=[
    {source:nodes[0] ,target:nodes[1] },
    {source:nodes[1] ,target:nodes[2] }

]
function Board({width,height}) {

    
    return (

        <svg width={width} height={height}>

    {
     nodes.map((n)=>{
           return  <Spot id={n.id}  label={n.label} x={n.x}  y={n.y} width={spotWidth}/>
            })
    }

    {
     links.map((e)=>{
           return  <Edge source={e.source} target={e.target} spotWidth={spotWidth} crossWidth={crossWidth} />
            })
    }

<g transform="translate(150,150)"> <rect width={20} height={20} transform="rotate(45,10,10)"/> </g>
<g transform="translate(450,450)"> <rect width={20} height={20} transform="rotate(45,10,10)" filter="drop-shadow( 0px 0px 10px #ffff00"/> </g>


        </svg>
    )
}

export default Board
