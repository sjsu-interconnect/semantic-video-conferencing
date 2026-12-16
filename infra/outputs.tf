output "edge1_public_ip" {
  description = "Client A (client_sender.py) connects here, port 7000"
  value       = aws_instance.edge["edge1"].public_ip
}

output "edge2_public_ip" {
  description = "Client B (client_receiver.py) connects here, port 7200"
  value       = aws_instance.edge["edge2"].public_ip
}

output "edge2_private_ip" {
  description = "Edge Server 1 connects to Edge Server 2 at this address (inside AWS): --edge2 <this>"
  value       = aws_instance.edge["edge2"].private_ip
}

output "ssh_edge1" {
  value = "ssh -i keys/edge-key.pem ubuntu@${aws_instance.edge["edge1"].public_ip}"
}

output "ssh_edge2" {
  value = "ssh -i keys/edge-key.pem ubuntu@${aws_instance.edge["edge2"].public_ip}"
}

output "ami_name" {
  value = data.aws_ami.dlami.name
}
