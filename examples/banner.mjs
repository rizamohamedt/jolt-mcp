// Render with "node examples/banner.mjs" from the repository root.
import { writeFileSync } from "node:fs";

let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="380" viewBox="0 0 1440 380" role="img" aria-label="Jolt MCP. Edit around the punchline.">
<defs>
  <linearGradient id="shade"><stop stop-color="#17171c"/><stop offset=".9" stop-color="#101014"/></linearGradient>
  <linearGradient id="cue"><stop stop-color="#f44f32"/><stop offset="1" stop-color="#ff7343"/></linearGradient>
</defs>
<rect width="1440" height="380" rx="23" fill="url(#shade)"/>
<g font-family="Arial,Helvetica,sans-serif">
 <g fill="#ff6341"><path d="M74 61h13v29H74zM94 52h13v47H94zM114 61h13v29h-13z" transform="skewX(-13) translate(16)"/></g>
 <text x="152" y="86" fill="#eeeef1" font-family="monospace" font-weight="600" font-size="25" letter-spacing="3">JOLT / MCP</text>
 <g fill="#fcf8ee" font-weight="bold" font-size="84" letter-spacing="-4.3">
  <text x="70" y="202">Edit around</text>
  <text x="70" y="293">the punchline<tspan fill="#ff6341">.</tspan></text>
 </g>
</g>
<g font-family="monospace" font-size="17">`;
const rect=(x,y,w,h,fill,r=0)=>{svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}"/>`};
const text=(x,y,s,c)=>{svg+=`<text x="${x}" y="${y}" fill="${c}">${s}</text>`};
const wave=(x,y,w,h,col,phase,decay=false)=>{
 for (let i=0;i<w;i+=5){
  const t=i/w, v=Math.abs(Math.cos(t*10+phase)*.8+Math.sin(t*39+phase)*.39);
  const amp=(decay?Math.exp(-4*t):.22+v*.7)*(.75+.25*Math.sin(i*2.2))*h;
  rect(x+i,y-Math.round(amp),3.25,Math.max(3,Math.round(amp)*2),col,1.5);
 }
}
for(let i=0;i<49;i++){
 const x=704+i*14;
 rect(x,86,1.65,i%12===0?19:i%3===0?13:7,"#686872");
 if(i%12===0)text(x-12,70,"0"+(i/12),"#b8b8c3");
}
rect(704,123,164,117,"#2b2b33",8);
rect(876,123,328,117,"#fee276",8);
rect(1212,123,164,117,"#2b2b33",8);
text(719,154,"Setup","#eaeaf0");text(892,154,"Punchline","#201e21");text(1228,154,"Reaction","#eaeaf0");
wave(719,198,135,30,"#9a9aa8",.7);wave(892,198,295,30,"#342b1a",.1);wave(1228,198,134,30,"#9a9aa8",1.3);
rect(704,249,672,67,"#222228",8);rect(1212,249,164,67,"url(#cue)",8);
text(1227,289,"SFX","#250f08");wave(1274,282,94,25,"#320e06",.44,true);
rect(1206.5,91,3,243,"#fff8ea");svg+='<path d="M1198 80h20v14l-10 10-10-10z" fill="#fff8ea"/></g></svg>';
writeFileSync("docs/hero.svg",svg+"\n");
