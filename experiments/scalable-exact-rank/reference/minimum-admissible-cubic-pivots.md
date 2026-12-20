# Counterexample to minimum-k among admissible cubic pivots

Gemini's follow-up strengthens the prescribed-schedule lower bound. Independently checked construction and finite traces. This is research for #120 / #125, not a feature or novelty claim.

For m≥10, use chain columns c_0,…,c_m; alternating hubs h_0,h_1; anchors w,w_1,w_2,z_1,…,z_4. Rows and coefficients:
- r_i, i=0,…,m−1: +1 at c_i, −1 at c_(i+1), −1 at h_(i mod 2).
- Four payload rows: +1 at c_0,h_0,h_1,w.
- g_i, i=1,…,m−2: +1 at c_i,c_(i+2),w_1,w_2.
- End guards: +1 at {c_(m−1),z_1,z_2,z_3}, {c_m,z_1,z_2,z_3}, {c_m,z_1,z_2,z_4}, respectively.
- Four additional rows: +1 at all four z columns.

There are E₀=7m+36 edges. For t=0,…,m−7, the unique cheapest admissible pivot is (r_t,c_t), where an admissible degree-three row or column pivot onto an axis of degree k+1 has at least k−1 target overlaps; cost is 2k. At the start of t, column c_t contains r_t, the four payloads, and guards g_1 through g_t (none at t=0). The first encountered guard g_t has its future c_(t+2) entry pending; the next older guard g_(t−1) still has c_(t+1) and the opposite hub; earlier guards have both hubs. Every migrating row keeps positive coefficients as the updates add its coefficient in c_t to each target. There are no cancellations. The overlaps are 4 at t=0 and t+3 thereafter, with k=t+4. Edge loss is 3 at the first pivot and 2 thereafter. All active degrees are at least 3 during the sequence of resulting graph states, so leaf and degree-two preprocessing does not affect the forced prefix.

Why no cheaper choice:
- The only degree-three rows are connectors. Their hub choices have strictly larger k throughout the prefix.
- At c_(t+1), the connector choices see no overlap in the degree-three start cases and exactly one in the later degree-four cases, below the respective thresholds. Further chain columns offer no overlap for connector choices; the alternating hubs and skip-two guards enforce this.
- The only degree-three columns are c_1 and c_2 initially and c_2 after the first step. Their neighboring rows have pairwise disjoint remaining column sets, so all of those transposed choices are inadmissible.

The required prefix costs Σ_{t=0}^{m−7}2(t+4)=(m−6)(m+1)=Θ(E₀²), regardless of tie-breaks. No claim is needed for the unexamined tail. This does not contradict the separate row-only O(E₀ log E₀) bound for choosing a neighbor of minimum degree among **all** neighbors; a cheaper neighbor here is inadmissible.

Independent exact-value simulation enumerated both orientations at each prefix step (including inadmissible competitors):

| m | E₀ | Target updates | Candidates enumerated | Minimum live degree |
|---:|---:|---:|---:|---:|
| 10 | 106 | 44 | 111 | 3 |
| 11 | 113 | 60 | 144 | 3 |
| 20 | 176 | 294 | 576 | 3 |
| 50 | 386 | 2244 | 3771 | 3 |
| 100 | 736 | 9494 | 15096 | 3 |

The implementation consequence is narrow: uncapped global minimum-k admissible scheduling is not a subquadratic guarantee. The separately tested caller-selected cubic kernel in #129 restricts both pivot axes to degree three and therefore has four target entries per call, but scanning, sorting, and repeated calls are not bounded by that four-target figure.

Reproduction (standalone JavaScript; counts, not timings):

```js
function run(m){
 const R=new Map(), put=(i,v)=>R.set(i,new Map(v)); const h0=m+1,h1=m+2,w=m+3,w1=m+4,w2=m+5,z0=m+6;
 for(let t=0;t<m;t++)put(t,[[t,1],[t+1,-1],[h0+t%2,-1]]);
 for(let j=0;j<4;j++)put(m+j,[[0,1],[h0,1],[h1,1],[w,1]]);
 for(let l=1;l<=m-2;l++)put(m+3+l,[[l,1],[l+2,1],[w1,1],[w2,1]]);
 put(2*m+2,[[m-1,1],[z0,1],[z0+1,1],[z0+2,1]]);
 put(2*m+3,[[m,1],[z0,1],[z0+1,1],[z0+2,1]]);
 put(2*m+4,[[m,1],[z0,1],[z0+1,1],[z0+3,1]]);
 for(let i=0;i<4;i++)put(2*m+5+i,Array.from({length:4},(_,j)=>[z0+j,1]));
 const columns=()=>{const C=new Map();for(const [i,row] of R)for(const [j,v] of row){if(!C.has(j))C.set(j,new Map());C.get(j).set(i,v);}return C;};
 let targets=0, candidates=0,minDegree=Infinity,largest=0;
 const edges=()=>[...R.values()].reduce((s,r)=>s+r.size,0), initial=edges();let frontier=[];
 for(let t=0;t<m-6;t++){
   const C=columns(), size=(x)=>[...x.values()].map(v=>v.size);
   minDegree=Math.min(minDegree,...size(R),...size(C));
   const all=[];
   for(const [i,row] of R)for(const [j] of row){const col=C.get(j);if(row.size!==3&&col.size!==3)continue;
     const o=[...col.keys()].filter(a=>a!==i).flatMap(a=>[...row.keys()].filter(b=>b!==j&&R.get(a).has(b))).length;
     for(const k of [...row.size===3?[col.size-1]:[],...col.size===3?[row.size-1]:[]]){candidates++;if(o>=k-1)all.push({i,j,k,o});}}
   all.sort((a,b)=>a.k-b.k);const b=all[0];if(!b||b.i!==t||b.j!==t||b.k!==t+4||(all[1]&&all[1].k<=b.k))throw Error(JSON.stringify({m,t,b,alt:all[1]}));
   if(t<4)frontier.push([t,b.k,b.o,all[1]?.k??null]);
   targets+=2*b.k;const pivot=R.get(t), before=edges();let z=0;
   for(const [i,a] of C.get(t))if(i!==t){const row=R.get(i);for(const [j,x] of pivot)if(j!==t){const v=(row.get(j)??0)-a*x;if(!v){z++;row.delete(j)}else{row.set(j,v);largest=Math.max(largest,Math.abs(v));}}row.delete(t);}
   R.delete(t);if(z||before-edges()!==(t===0?3:2))throw Error(JSON.stringify({m,t,z,before,after:edges()}));
 }
 const C=columns();minDegree=Math.min(minDegree,...[...R.values(),...C.values()].map(x=>x.size));if(initial!==7*m+36||targets!==(m-6)*(m+1)||minDegree<3||largest>m+1)throw Error('totals');
 return {m,initial,targets,candidates,minDegree,largest,frontier};}
for (const m of [10, 11, 20, 50, 100]) console.log(run(m));
```
