import pytest
import json
from app.main import app

@pytest.fixture
def client():
    """Create a test client"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_health_check(client):
    """Test health check endpoint"""
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'

def get_sample_data():
    """Returns a sample of valid data"""
    return {
        "flow_duration": 1.5, "Duration": 2.3, "Rate": 150.5, "Srate": 100.2,
        "fin_flag_number": 1, "syn_flag_number": 2, "rst_flag_number": 0,
        "psh_flag_number": 5, "ack_flag_number": 10, "ece_flag_number": 0,
        "cwr_flag_number": 0, "ack_count": 15, "syn_count": 3, "fin_count": 1,
        "rst_count": 0, "HTTP": 1, "HTTPS": 0, "DNS": 0, "Telnet": 0, "SMTP": 0,
        "SSH": 0, "IRC": 0, "TCP": 1, "UDP": 0, "DHCP": 0, "ARP": 0, "ICMP": 0,
        "IPv": 1, "LLC": 0, "Tot sum": 1500.5, "Min": 40.0, "Max": 1460.0,
        "AVG": 750.25, "Std": 450.3, "Tot size": 15000, "IAT": 0.01, "Number": 20,
        "Magnitue": 100.5, "Radius": 50.2, "Covariance": 0.8, "Variance": 0.64,
        "Weight": 1.0
    }

def test_predict_valid_input(client):
    """Test prediction with valid input"""
    test_data = get_sample_data()
    response = client.post('/predict',
                          json=test_data,
                          content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'prediction' in data
    assert 'prediction_label' in data
    assert 'confidence' in data

def test_predict_invalid_input(client):
    """Test prediction with invalid input"""
    test_data = get_sample_data()
    del test_data['flow_duration']  # Remove a feature
    response = client.post('/predict',
                          json=test_data,
                          content_type='application/json')
    assert response.status_code == 400

def test_predict_missing_features(client):
    """Test prediction with missing features"""
    test_data = {}
    response = client.post('/predict',
                          json=test_data,
                          content_type='application/json')
    assert response.status_code == 400