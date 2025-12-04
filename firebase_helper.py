import json
from firebase_admin import credentials, initialize_app, firestore, auth, exceptions
import time
import requests


def initialize_firebase_app(firebase_config_str: str):
   
    if not firebase_config_str:
        return None

    try:
        return initialize_app()
    except ValueError:
        config = json.loads(firebase_config_str)
        class MockCredentials(credentials.Base):
            def __init__(self, project_id):
                self.project_id = project_id
            def get_credential(self):
                return None
            def get_project_id(self):
                return self.project_id
        
        mock_cred = MockCredentials(config.get('projectId'))
        
        return initialize_app(mock_cred)
    except Exception as e:
        print(f"Error initializing Firebase app: {e}")
        return None

def get_firestore_db(app):
    if app:
        return firestore.client(app)
    return None

def get_auth_client(app):
    if app:
        return auth.get_auth(app)
    return None


def sign_in_user(auth_client, initial_auth_token: str = None):
   
    if not auth_client:
        return None
    
    try:
        if initial_auth_token:
            
            try:
           
                decoded_token = auth_client.verify_id_token(initial_auth_token)
                return MockUser(decoded_token['uid'])

            except exceptions.FirebaseError:
          
                pass


   
        return MockUser(get_or_generate_anon_uid())
        
    except Exception as e:
        print(f"Auth error: {e}")
        return None

class MockUser:
    def __init__(self, uid):
        self.uid = uid

def get_or_generate_anon_uid():
    return "anon-" + time.strftime("%Y%m%d%H%M%S")


def save_doc(db, collection_path: str, data: dict, doc_id: str = None):
    if not db: return

    cleaned_data = {k: v for k, v in data.items() if not isinstance(v, (pd.Series, np.ndarray))}
    
    max_retries = 5
    delay = 1

    for attempt in range(max_retries):
        try:
            collection_ref = db.collection(collection_path)
            
            if doc_id:
                collection_ref.document(doc_id).set(cleaned_data)
            else:
                collection_ref.add(cleaned_data)
            return
        except exceptions.DeadlineExceeded:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
            else:
                raise
        except Exception as e:
            print(f"Error saving document to {collection_path}: {e}")
            raise

def load_docs(db, collection_path: str, query_filters: list = None) -> list:
    if not db: return []

    max_retries = 5
    delay = 1
    
    for attempt in range(max_retries):
        try:
            query = db.collection(collection_path)
            
            if query_filters:
                for field, op, value in query_filters:
                    query = query.where(field, op, value)

            docs = query.stream()
            return [doc.to_dict() for doc in docs]

        except exceptions.DeadlineExceeded:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
            else:
                raise
        except Exception as e:
            print(f"Error loading documents from {collection_path}: {e}")
            return []
    return []


try:
    import pandas as pd
    import numpy as np
except ImportError:
    
    class pd:
        class Series: pass
        class DataFrame: pass
    class np:
        class ndarray: pass