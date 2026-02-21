import React, { useState, useEffect, useRef } from 'react';
import { Shield, Zap, Eye, AlertTriangle } from 'lucide-react';

const AutonomousGridSimulation = () => {
  // Simulation state
  const [simTime, setSimTime] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const [speed, setSpeed] = useState(100);
  const [packets, setPackets] = useState([]);
  
  // Grid nodes
  const [nodes, setNodes] = useState([
    { id: 5, name: 'Hospital District', x: 200, y: 150, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 10, name: 'Residential Zone', x: 350, y: 150, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 25, name: 'Industrial Complex', x: 500, y: 150, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 49, name: 'Data Center Hub', x: 650, y: 150, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 54, name: 'Airport Terminal', x: 200, y: 300, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 59, name: 'Commercial District', x: 350, y: 300, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 77, name: 'Financial Center', x: 500, y: 300, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 80, name: 'University Campus', x: 650, y: 300, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 89, name: 'Manufacturing Plant', x: 200, y: 450, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 90, name: 'Medical Research', x: 350, y: 450, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 100, name: 'Transit Station', x: 500, y: 450, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
    { id: 110, name: 'Emergency Services', x: 650, y: 450, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0, currentAttack: null },
  ]);
  
  // Agent states
  const [agents, setAgents] = useState({
    sentinel: { status: 'active', score: 0, activeAlerts: 0 },
    prophet: { status: 'active', score: 0, predictions: [] },
    guardian: { status: 'standby', activeActions: [] }
  });
  
  // Statistics
  const [stats, setStats] = useState({
    totalAttacks: 0,
    prevented: 0,
    succeeded: 0,
    multiAttacks: 0
  });
  
  // Event log
  const [events, setEvents] = useState([]);
  const maxEvents = 10;
  
  const attackTimeouts = useRef(new Map());
  
  const getFormattedTime = (seconds) => {
    const days = Math.floor(seconds / 86400);
    const hours = Math.floor((seconds % 86400) / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;
    return `Day ${days}, ${hours.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };
  
  const addEvent = (message, type = 'info') => {
    const timestamp = getFormattedTime(simTime);
    setEvents(prev => [{
      time: timestamp,
      message,
      type
    }, ...prev].slice(0, maxEvents));
  };
  
  const getNodeColor = (status) => {
    switch(status) {
      case 'normal': return '#60a5fa';
      case 'predicted': return '#fbbf24';
      case 'attack': return '#fb923c';
      case 'succeeded': return '#ef4444';
      case 'prevented': return '#22c55e';
      default: return '#60a5fa';
    }
  };
  

  
  const detectWithSentinel = () => {
    return {
      detected: Math.random() > 0.005,
      score: 0.88 + Math.random() * 0.10
    };
  };
  
  const predictWithProphet = () => {
    return {
      predicted: Math.random() > 0.20,
      score: 0.80 + Math.random() * 0.16
    };
  };
  
  const respondWithGuardian = (sentinelScore, prophetScore, isMultiAttack = false) => {
    const combinedScore = (sentinelScore * 0.6 + prophetScore * 0.4);
    const baseResponseTime = Math.random() * 1.0;
    
    const responseTime = isMultiAttack ? baseResponseTime * 1.15 : baseResponseTime;
    const successThreshold = isMultiAttack ? 0.60 : 0.55;
    
    const success = combinedScore > successThreshold && responseTime < 1.8;
    
    return {
      success,
      responseTime,
      action: success ? 'isolate_sensor' : 'too_slow'
    };
  };
  
  const generateAttack = () => {
    const attackTypes = ['FDIA', 'DER_manipulation'];
    const attackType = attackTypes[Math.floor(Math.random() * attackTypes.length)];
    
    const isMultiAttack = Math.random() < 0.10;
    
    if (isMultiAttack) {
      const numTargets = 2 + Math.floor(Math.random() * 2);
      const availableNodes = nodes.filter(n => n.status === 'normal');
      const targets = [];
      const usedIndices = new Set();
      
      for (let i = 0; i < Math.min(numTargets, availableNodes.length); i++) {
        let randomIndex;
        do {
          randomIndex = Math.floor(Math.random() * availableNodes.length);
        } while (usedIndices.has(randomIndex));
        
        usedIndices.add(randomIndex);
        targets.push(availableNodes[randomIndex].id);
      }
      
      return {
        isMulti: true,
        targets,
        type: attackType,
        timestamp: simTime
      };
    } else {
      const availableNodes = nodes.filter(n => n.status === 'normal');
      if (availableNodes.length === 0) return null;
      
      const target = availableNodes[Math.floor(Math.random() * availableNodes.length)];
      
      return {
        isMulti: false,
        targets: [target.id],
        type: attackType,
        timestamp: simTime
      };
    }
  };
  
  const executeAttack = (nodeId, attackType) => {
    const prediction = predictWithProphet();
    
    if (prediction.predicted) {
      setNodes(prev => prev.map(n => 
        n.id === nodeId ? { ...n, status: 'predicted' } : n
      ));
      
      setAgents(prev => ({
        ...prev,
        prophet: { 
          ...prev.prophet, 
          status: 'warning',
          score: prediction.score,
          predictions: [...prev.prophet.predictions, nodeId]
        }
      }));
      
      addEvent(` Prophet predicts ${attackType} on Node ${nodeId}`, 'warning');
      
      setTimeout(() => initiateAttack(nodeId, attackType, prediction.score), 2000);
    } else {
      initiateAttack(nodeId, attackType, 0);
    }
  };
  
  const initiateAttack = (nodeId, attackType, prophetScore) => {
    setNodes(prev => prev.map(n => 
      n.id === nodeId ? { ...n, status: 'attack', currentAttack: attackType } : n
    ));
    
    const detection = detectWithSentinel();
    
    if (detection.detected) {
      setAgents(prev => ({
        ...prev,
        sentinel: { 
          ...prev.sentinel, 
          status: 'alert',
          score: detection.score,
          activeAlerts: prev.sentinel.activeAlerts + 1
        }
      }));
      
      addEvent(` Sentinel detects ${attackType} on Node ${nodeId} (${(detection.score * 100).toFixed(0)}%)`, 'alert');
      
      const response = respondWithGuardian(detection.score, prophetScore, false);
      
      setAgents(prev => ({
        ...prev,
        guardian: {
          ...prev.guardian,
          status: 'active',
          activeActions: [...prev.guardian.activeActions, { nodeId, action: response.action }]
        }
      }));
      
      setTimeout(() => {
        resolveAttack(nodeId, response.success, attackType);
      }, response.responseTime * 1000);
      
    } else {
      setTimeout(() => {
        resolveAttack(nodeId, false, attackType);
      }, 1000);
    }
  };
  
  const resolveAttack = (nodeId, prevented, attackType) => {
    if (prevented) {
      setNodes(prev => prev.map(n => 
        n.id === nodeId ? { 
          ...n, 
          status: 'prevented', 
          attacksPrevented: n.attacksPrevented + 1,
          currentAttack: null
        } : n
      ));
      
      setStats(prev => ({ ...prev, prevented: prev.prevented + 1 }));
      addEvent(` Attack on Node ${nodeId} PREVENTED by Guardian`, 'success');
      
      setTimeout(() => {
        setNodes(prev => prev.map(n => 
          n.id === nodeId ? { ...n, status: 'normal' } : n
        ));
        
        setAgents(prev => ({
          sentinel: { ...prev.sentinel, status: 'active', activeAlerts: Math.max(0, prev.sentinel.activeAlerts - 1) },
          prophet: { ...prev.prophet, status: 'active', predictions: prev.prophet.predictions.filter(id => id !== nodeId) },
          guardian: { ...prev.guardian, status: prev.guardian.activeActions.length > 1 ? 'active' : 'standby', activeActions: prev.guardian.activeActions.filter(a => a.nodeId !== nodeId) }
        }));
      }, 2000);
      
    } else {
      setNodes(prev => prev.map(n => 
        n.id === nodeId ? { 
          ...n, 
          status: 'succeeded', 
          attacksSucceeded: n.attacksSucceeded + 1,
          currentAttack: null
        } : n
      ));
      
      setStats(prev => ({ ...prev, succeeded: prev.succeeded + 1 }));
      addEvent(` Attack on Node ${nodeId} SUCCEEDED - Response too slow`, 'error');
      
      setTimeout(() => {
        setNodes(prev => prev.map(n => 
          n.id === nodeId ? { ...n, status: 'normal' } : n
        ));
        
        setAgents(prev => ({
          sentinel: { ...prev.sentinel, status: 'active', activeAlerts: Math.max(0, prev.sentinel.activeAlerts - 1) },
          prophet: { ...prev.prophet, status: 'active', predictions: prev.prophet.predictions.filter(id => id !== nodeId) },
          guardian: { ...prev.guardian, status: prev.guardian.activeActions.length > 1 ? 'active' : 'standby', activeActions: prev.guardian.activeActions.filter(a => a.nodeId !== nodeId) }
        }));
      }, 5000);
    }
  };
  
  // Main simulation loop
  useEffect(() => {
    if (!isRunning) return;
    
    const interval = setInterval(() => {
      setSimTime(prev => prev + 1);
      
      // Update packet positions
      setPackets(prev => prev.map(p => ({
        ...p,
        progress: Math.min(1, p.progress + p.speed)
      })).filter(p => p.progress < 1));
      
      // Spawn new packets frequently (20% chance)
      if (Math.random() < 0.20) {
        const normalNodes = nodes.filter(n => n.status === 'normal');
        
        if (normalNodes.length >= 2) {
          const fromNode = normalNodes[Math.floor(Math.random() * normalNodes.length)];
          let toNode;
          do {
            toNode = normalNodes[Math.floor(Math.random() * normalNodes.length)];
          } while (toNode.id === fromNode.id);
          
          const colors = ['#ffffff', '#c084fc'];
          const color = colors[Math.floor(Math.random() * colors.length)];
          const packetId = `packet-${Date.now()}-${Math.random()}`;
          
          const newPacket = {
            id: packetId,
            fromX: fromNode.x,
            fromY: fromNode.y,
            toX: toNode.x,
            toY: toNode.y,
            color: color,
            progress: 0,
            speed: 0.02 + Math.random() * 0.02
          };
          
          setPackets(prev => [...prev, newPacket]);
        }
      }
      
      if (Math.random() < 0.0001) {
        const attack = generateAttack();
        
        if (attack) {
          setStats(prev => ({
            ...prev,
            totalAttacks: prev.totalAttacks + attack.targets.length,
            multiAttacks: attack.isMulti ? prev.multiAttacks + 1 : prev.multiAttacks
          }));
          
          if (attack.isMulti) {
            addEvent(` MULTI-ATTACK on Nodes ${attack.targets.join(', ')} (${attack.type})`, 'critical');
          } else {
            addEvent(` ${attack.type} attack initiated on Node ${attack.targets[0]}`, 'attack');
          }
          
          attack.targets.forEach(targetId => {
            executeAttack(targetId, attack.type);
          });
        }
      }
    }, 1000 / speed);
    
    return () => clearInterval(interval);
  }, [isRunning, simTime, speed, nodes]);
  
  const getMostVulnerable = () => {
    return nodes
      .filter(n => n.attacksSucceeded > 0)
      .sort((a, b) => b.attacksSucceeded - a.attacksSucceeded)
      .slice(0, 3);
  };
  
  const getAgentStatusColor = (status) => {
    switch(status) {
      case 'active': return 'text-green-400';
      case 'alert': case 'warning': return 'text-yellow-400';
      case 'standby': return 'text-gray-400';
      default: return 'text-blue-400';
    }
  };
  
  return (
    <div className="w-screen min-h-screen bg-gray-900 text-white overflow-y-auto overflow-x-hidden fixed left-0 top-0">
      <div className="w-full p-4">
        <div className="mb-4 flex justify-between items-center">
          <div>
            <h1 className="text-3xl font-bold mb-1">Autonomous Smart Grid Threat Defense System</h1>
            <p className="text-gray-400">IEEE 118-Bus Network - Digital Twin Predictive AI Protection</p>
          </div>
          <div className="text-right">
            <div className="text-2xl font-mono mb-1">{getFormattedTime(simTime)}</div>
            <div className="text-sm text-gray-400">Speed: {speed}x | {isRunning ? '▶️ Running' : '⏸️ Paused'}</div>
          </div>
        </div>
        
        <div className="mb-4 flex gap-2">
          <button
            onClick={() => setIsRunning(!isRunning)}
            className={`px-6 py-2 rounded font-semibold ${isRunning ? 'bg-yellow-600 hover:bg-yellow-700' : 'bg-green-600 hover:bg-green-700'}`}
          >
            {isRunning ? '⏸️ Pause' : '▶️ Start'} Simulation
          </button>
          <button
            onClick={() => { 
              setSimTime(0); 
              setNodes(nodes.map(n => ({ ...n, status: 'normal', attacksPrevented: 0, attacksSucceeded: 0 }))); 
              setStats({ totalAttacks: 0, prevented: 0, succeeded: 0, multiAttacks: 0 }); 
              setEvents([]);
              setPackets([]);
            }}
            className="px-6 py-2 bg-gray-600 hover:bg-gray-700 rounded font-semibold"
          >
            🔄 Reset
          </button>
          <select
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            className="px-4 py-2 bg-gray-700 rounded font-semibold"
          >
            <option value={1}>Real-time (1x)</option>
            <option value={10}>Fast (10x)</option>
            <option value={100}>Very Fast (100x)</option>
            <option value={500}>Ultra Fast (500x)</option>
          </select>
        </div>
        
        <div className="grid grid-cols-3 gap-4 w-full">
          <div className="col-span-2 bg-gray-800 rounded-lg p-6 w-full">
            <h2 className="text-xl font-semibold mb-4">Grid Network Topology</h2>
            
            <svg width="800" height="550" className="bg-gray-900 rounded">
              {/* Connection lines */}
              {nodes.map((node, i) => 
                nodes.slice(i + 1).map(other => (
                  <line
                    key={`${node.id}-${other.id}`}
                    x1={node.x}
                    y1={node.y}
                    x2={other.x}
                    y2={other.y}
                    stroke="#374151"
                    strokeWidth="1"
                    opacity="0.3"
                  />
                ))
              )}
              
              {/* Packet animations - using manual position calculation */}
              {packets.map(packet => {
                const x = packet.fromX + (packet.toX - packet.fromX) * packet.progress;
                const y = packet.fromY + (packet.toY - packet.fromY) * packet.progress;
                
                return (
                  <circle
                    key={packet.id}
                    cx={x}
                    cy={y}
                    r="5"
                    fill={packet.color}
                    opacity="0.9"
                  />
                );
              })}

              {/* Nodes */}
              {nodes.map(node => {
                const color = getNodeColor(node.status);
                const isPulsing = ['predicted', 'attack'].includes(node.status);
                
                return (
                  <g key={node.id}>
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r="25"
                      fill={color}
                      stroke={isPulsing ? '#fff' : color}
                      strokeWidth={isPulsing ? '3' : '2'}
                      opacity={isPulsing ? '0.9' : '1'}
                    >
                      {isPulsing && (
                        <animate
                          attributeName="r"
                          values="25;30;25"
                          dur="1s"
                          repeatCount="indefinite"
                        />
                      )}
                    </circle>
                    
                    <text
                      x={node.x}
                      y={node.y + 5}
                      textAnchor="middle"
                      fill="white"
                      fontSize="14"
                      fontWeight="bold"
                    >
                      {node.id}
                    </text>
                    
                    <text
                      x={node.x}
                      y={node.y - 35}
                      textAnchor="middle"
                      fill="white"
                      fontSize="10"
                    >
                      {node.name}
                    </text>
                    
                    {(node.attacksSucceeded > 0 || node.attacksPrevented > 0) && (
                      <g>
                        {node.attacksSucceeded > 0 && (
                          <>
                            <rect
                              x={node.x + 20}
                              y={node.y - 15}
                              width="25"
                              height="18"
                              fill="#ef4444"
                              rx="3"
                            />
                            <text
                              x={node.x + 32}
                              y={node.y - 2}
                              textAnchor="middle"
                              fill="white"
                              fontSize="11"
                              fontWeight="bold"
                            >
                              ⚠{node.attacksSucceeded}
                            </text>
                          </>
                        )}
                        
                        {node.attacksPrevented > 0 && (
                          <>
                            <rect
                              x={node.x + 20}
                              y={node.y + 2}
                              width="25"
                              height="18"
                              fill="#22c55e"
                              rx="3"
                            />
                            <text
                              x={node.x + 32}
                              y={node.y + 15}
                              textAnchor="middle"
                              fill="white"
                              fontSize="11"
                              fontWeight="bold"
                            >
                              ✓{node.attacksPrevented}
                            </text>
                          </>
                        )}
                      </g>
                    )}
                    
                    {node.currentAttack && (
                      <text
                        x={node.x}
                        y={node.y + 45}
                        textAnchor="middle"
                        fill="#fb923c"
                        fontSize="9"
                        fontWeight="bold"
                      >
                        {node.currentAttack}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
            
            <div className="mt-4 flex gap-6 text-sm">
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded-full bg-blue-400"></div>
                <span>Normal</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded-full bg-yellow-400"></div>
                <span>Predicted</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded-full bg-orange-400"></div>
                <span>Active Attack</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded-full bg-red-500"></div>
                <span>Succeeded</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded-full bg-green-500"></div>
                <span>Prevented</span>
              </div>
            </div>
          </div>
          
          <div className="w-full space-y-4">
            <div className="bg-gray-800 rounded-lg p-4">
              <h2 className="text-xl font-semibold mb-3">AI Agent Status</h2>
              
              <div className="space-y-3">
                <div className="flex items-center justify-between p-3 bg-gray-700 rounded">
                  <div className="flex items-center gap-2">
                    <Eye className="w-5 h-5" />
                    <span className="font-medium">Sentinel</span>
                  </div>
                  <span className={`text-lg font-bold ${getAgentStatusColor(agents.sentinel.status)}`}>
                    {agents.sentinel.status === 'alert' ? '⚠️' : '✓'}
                  </span>
                </div>
                {agents.sentinel.status === 'alert' && (
                  <div className="text-xs text-gray-400 px-3">
                    Score: {(agents.sentinel.score * 100).toFixed(0)}% | Active: {agents.sentinel.activeAlerts}
                  </div>
                )}
                
                <div className="flex items-center justify-between p-3 bg-gray-700 rounded">
                  <div className="flex items-center gap-2">
                    <Zap className="w-5 h-5" />
                    <span className="font-medium">Prophet</span>
                  </div>
                  <span className={`text-lg font-bold ${getAgentStatusColor(agents.prophet.status)}`}>
                    {agents.prophet.status === 'warning' ? '🟡' : '✓'}
                  </span>
                </div>
                {agents.prophet.predictions.length > 0 && (
                  <div className="text-xs text-gray-400 px-3">
                    Predicting threats on: {agents.prophet.predictions.join(', ')}
                  </div>
                )}
                
                <div className="flex items-center justify-between p-3 bg-gray-700 rounded">
                  <div className="flex items-center gap-2">
                    <Shield className="w-5 h-5" />
                    <span className="font-medium">Guardian</span>
                  </div>
                  <span className={`text-lg font-bold ${getAgentStatusColor(agents.guardian.status)}`}>
                    {agents.guardian.status === 'active' ? '🛡️' : '○'}
                  </span>
                </div>
                {agents.guardian.activeActions.length > 0 && (
                  <div className="text-xs text-gray-400 px-3">
                    Active: {agents.guardian.activeActions.length} countermeasures
                  </div>
                )}
              </div>
            </div>
            
            <div className="bg-gray-800 rounded-lg p-4">
              <h2 className="text-xl font-semibold mb-3">Attack Statistics</h2>
              
              <div className="space-y-2 text-sm">
                <div className="flex justify-between">
                  <span>Total Attacks:</span>
                  <span className="font-bold text-yellow-400">{stats.totalAttacks}</span>
                </div>
                <div className="flex justify-between">
                  <span>Prevented:</span>
                  <span className="font-bold text-green-400">{stats.prevented}</span>
                </div>
                <div className="flex justify-between">
                  <span>Succeeded:</span>
                  <span className="font-bold text-red-400">{stats.succeeded}</span>
                </div>
                <div className="flex justify-between">
                  <span>Multi-Attacks:</span>
                  <span className="font-bold text-orange-400">{stats.multiAttacks}</span>
                </div>
                <div className="flex justify-between pt-2 border-t border-gray-600">
                  <span>Prevention Rate:</span>
                  <span className="font-bold text-blue-400">
                    {stats.totalAttacks > 0 ? ((stats.prevented / stats.totalAttacks) * 100).toFixed(1) : 0}%
                  </span>
                </div>
              </div>
              
              {getMostVulnerable().length > 0 && (
                <div className="mt-4 pt-3 border-t border-gray-600">
                  <div className="text-sm font-semibold mb-2">Most Vulnerable:</div>
                  {getMostVulnerable().map(node => (
                    <div key={node.id} className="text-xs text-red-400 mb-1">
                      Node {node.id}: ⚠️ {node.attacksSucceeded} succeeded
                    </div>
                  ))}
                </div>
              )}
            </div>
            
            <div className="bg-gray-800 rounded-lg p-4">
              <h2 className="text-xl font-semibold mb-3">Event Timeline</h2>
              
              <div className="space-y-2 text-xs max-h-80 overflow-y-auto">
                {events.length === 0 ? (
                  <p className="text-gray-500 italic">No events yet. Start simulation.</p>
                ) : (
                  events.map((event, idx) => (
                    <div key={idx} className="flex flex-col gap-1 pb-2 border-b border-gray-700">
                      <div className="text-gray-500 font-mono">{event.time}</div>
                      <div className={
                        event.type === 'success' ? 'text-green-400' :
                        event.type === 'error' ? 'text-red-400' :
                        event.type === 'warning' ? 'text-yellow-400' :
                        event.type === 'critical' ? 'text-orange-400' :
                        'text-gray-300'
                      }>
                        {event.message}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default AutonomousGridSimulation;